"""RAG по учебному корпусу ПромТеха (data/corpus).

Ответ «из памяти» модели не засчитывается, поэтому поиск — отдельный контур:
корпус режется на куски по разделам, куски индексируются, на запрос возвращаются
самые близкие куски с источником (doc_id, раздел, файл) и оценкой уверенности.
Сам ответ из них собирает агент; здесь модель не вызывается.

Два бэкенда поиска (выбор: переменная RAG_BACKEND = auto | dense | bm25):

  dense — семантический поиск тем же способом, что в модулях 3–4: эмбеддинги
          paraphrase-multilingual-MiniLM-L12-v2 + косинусное сходство. Без Docker
          и Qdrant: корпус крошечный, матрица эмбеддингов лежит в памяти (numpy).
  bm25  — лексический поиск (BM25 по основам слов). Работает без скачивания моделей
          и без интернета; нужен как резерв, если модель эмбеддингов недоступна.

В режиме auto берётся dense, а при любой проблеме с ним — bm25 (с предупреждением
в stderr). Оба бэкенда отдают оценку в диапазоне 0..1 и режутся по порогу
MIN_SCORE: нет уверенных кусков — вернётся пустой список, а не «самое похожее».

ВАЖНО: этот модуль импортируется MCP-сервером, у которого stdout занят
протоколом. Поэтому здесь НИКАКИХ print в stdout — только stderr.

Запуск для проверки и подбора порога:
    python rag.py "срок устранения критичных неисправностей насосов"
    python rag.py "инциденты" --equipment НМ-205
    python rag.py --probe
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import sys
import textwrap
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from shared import CORPUS_DIR, DATA_DIR, norm_code, read_json

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"   # как в module_03 / module_04
CACHE_DIR = DATA_DIR / ".index_cache"

# Пороги уверенности. dense — тот же 0.3, что подобран в модуле 4 (на своей машине
# проверь: `python rag.py --probe`). bm25 — свой: оценка нормирована в 0..1, порог
# 0.21 подобран на контрольных запросах — отсекает «отпуск мастера смены» (0.205)
# и пропускает «срок устранения критичных неисправностей» (0.40).
# Порог — только первая линия обороны: лексика пропускает и случайные совпадения
# («график отпусков» цепляет «график работ»). Вторая линия — агент сам читает текст
# найденного куска и честно пишет, что он не отвечает на вопрос.
MIN_SCORE = {"dense": 0.30, "bm25": 0.21}
DEFAULT_TOP_K = 4


# ====================================================================
#  ЧАНКИ
# ====================================================================

@dataclass
class Chunk:
    doc_id: str
    doc_type: str
    title: str
    equipment: list[str]      # коды оборудования документа; пусто — общий документ (регламент)
    section: str              # заголовок раздела
    clause: str               # номер пункта («5.1») или ""
    text: str
    file: str                 # путь к файлу корпуса относительно проекта
    index_text: str = field(default="", repr=False)

    @property
    def ref(self) -> str:
        """Ссылка на источник в том виде, как её увидит человек в сменном листе."""
        place = f"п. {self.clause}" if self.clause else textwrap.shorten(self.section, 48, placeholder="…")
        return f"{self.doc_id}, {place}"


_HEADING = re.compile(r"(?m)^(?=#{1,4}\s)")
_CLAUSE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s")


def _split_record(text: str) -> list[tuple[str, str]]:
    """Режет текст записи на (заголовок, тело) по markdown-заголовкам.

    В корпусе одна запись иногда содержит сразу несколько разделов — режем по
    заголовкам, чтобы пункт 5.1 не тонул в соседних.
    """
    pieces = []
    for part in _HEADING.split(text):
        part = part.strip()
        if not part:
            continue
        first, _, rest = part.partition("\n")
        if first.startswith("#"):
            heading = first.lstrip("#").strip().strip("*").strip()
            pieces.append((heading, part))
        else:
            pieces.append(("", part))
    return pieces


def load_chunks(corpus_dir: Path = CORPUS_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen: set[tuple[str, str]] = set()
    for path in sorted(Path(corpus_dir).glob("*.json")):
        doc = read_json(path)
        rel = str(path.relative_to(path.parent.parent.parent)).replace("\\", "/")
        for rec in doc.get("records", []):
            for heading, body in _split_record(rec.get("text", "")):
                heading = heading or rec.get("section") or doc.get("title", "")
                key = (doc["doc_id"], re.sub(r"\s+", " ", body).strip())
                if len(body) < 30 or key in seen:     # дубли и обрывки не индексируем
                    continue
                seen.add(key)
                m = _CLAUSE.match(heading)
                chunk = Chunk(
                    doc_id=doc["doc_id"],
                    doc_type=doc.get("type", ""),
                    title=doc.get("title", ""),
                    equipment=list(doc.get("equipment") or []),
                    section=heading,
                    clause=m.group(1) if m else "",
                    text=body,
                    file=rel,
                )
                # В индекс уходит текст с «шапкой» документа: так кусок про срок
                # ремонта знает, что он из регламента по насосам.
                chunk.index_text = (
                    f"{chunk.title}. {' '.join(chunk.equipment)}. {chunk.section}. {body}"
                )
                chunks.append(chunk)
    return chunks


# ====================================================================
#  BM25 (лексический резерв)
# ====================================================================

_STOP = set(
    "и в во не на с со по к о об от до за из у а но или же ли бы то это как что "
    "при для без над под про через их его ее ее им ей мне мы вы он она они "
    "есть был была были быть будет нужно надо какой какая какое какие каков "
    "который которая которые если когда где есть".split()
)
_ENDINGS = sorted(
    "ами ями ого его ому ему ыми ими ая яя ое ее ые ие ый ий ой ую юю ов ев ей ах ях "
    "ом ем ам ям ых их ым им ется ются ает ают ет ут ют ит ят ть ла ли ло а я о е ы и у ю ь й".split(),
    key=len,
    reverse=True,
)
_WORD = re.compile(r"[a-zа-яё0-9]+")


def _stem(tok: str) -> str:
    """Грубая основа слова: срезаем окончание и берём первые 5 символов."""
    for end in _ENDINGS:
        if tok.endswith(end) and len(tok) - len(end) >= 3:
            tok = tok[: -len(end)]
            break
    return tok[:5]


def tokenize(text: str) -> list[str]:
    toks = _WORD.findall(text.lower().replace("ё", "е"))
    return [_stem(t) for t in toks if t not in _STOP and (len(t) > 1 or t.isdigit())]


class Bm25Index:
    K1, B = 1.5, 0.75

    def __init__(self, chunks: list[Chunk]):
        self.docs = [Counter(tokenize(c.index_text)) for c in chunks]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        """Оценка каждого куска, нормированная в 0..1 (доля от «идеального» совпадения)."""
        q_terms = set(tokenize(query))
        if not q_terms:
            return [0.0] * len(self.docs)
        # Слово запроса, которого нет во всём корпусе («отпуск», «борщ»), не находит
        # ничего, но в знаменатель входит с максимальным весом: чем больше смысла
        # запроса корпус не покрывает, тем ниже уверенность. Без этого вопрос про
        # отпуск «совпадал» бы с регламентом по словам «оформить» и «мастер смены».
        unseen_idf = math.log(1 + (len(self.docs) + 0.5) / 0.5)
        ceiling = sum(self.idf.get(t, unseen_idf) * (self.K1 + 1) for t in q_terms)
        out = []
        for doc, dl in zip(self.docs, self.len):
            s = 0.0
            for t in q_terms:
                if t not in self.idf:
                    continue
                tf = doc.get(t, 0)
                if tf:
                    norm = tf + self.K1 * (1 - self.B + self.B * dl / self.avg)
                    s += self.idf[t] * tf * (self.K1 + 1) / norm
            out.append(s / ceiling)
        return out


# ====================================================================
#  DENSE (как в модулях 3–4)
# ====================================================================

class DenseIndex:
    def __init__(self, chunks: list[Chunk]):
        import numpy as np
        from sentence_transformers import SentenceTransformer

        self.np = np
        self.model = SentenceTransformer(MODEL_NAME)
        texts = [c.index_text for c in chunks]
        key = hashlib.sha256((MODEL_NAME + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
        cache = CACHE_DIR / f"dense_{key}.npy"
        if cache.exists():
            self.matrix = np.load(cache)
        else:
            self.matrix = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.matrix)

    def scores(self, query: str) -> list[float]:
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        return [float(x) for x in self.matrix @ q]   # косинус: векторы нормированы


# ====================================================================
#  RETRIEVER
# ====================================================================

def _warn(msg: str) -> None:
    print(f"[rag] {msg}", file=sys.stderr, flush=True)


class Retriever:
    def __init__(self, backend: str | None = None, corpus_dir: Path = CORPUS_DIR):
        self.chunks = load_chunks(corpus_dir)
        if not self.chunks:
            raise RuntimeError(f"Корпус пуст: нет данных в {corpus_dir}")
        wanted = (backend or os.getenv("RAG_BACKEND") or "auto").lower()
        self.index, self.backend = self._build(wanted)
        self.min_score = MIN_SCORE[self.backend]

    def _build(self, wanted: str):
        if wanted in ("auto", "dense"):
            try:
                return DenseIndex(self.chunks), "dense"
            except Exception as exc:        # нет пакета, нет модели, нет сети — не крах
                if wanted == "dense":
                    raise
                _warn(f"dense-поиск недоступен ({type(exc).__name__}: {exc}); работаю на BM25")
        return Bm25Index(self.chunks), "bm25"

    def search(self, query: str, equipment_id: str = "", top_k: int = DEFAULT_TOP_K) -> dict:
        """Возвращает {"backend", "min_score", "best_score", "hits": [...]}.

        equipment_id — необязательный фильтр: документы по этой единице оборудования
        плюс общие документы (регламенты). Записи о другом оборудовании отсекаются.
        """
        scores = self.index.scores(query)
        want = norm_code(equipment_id) if equipment_id else ""
        ranked = []
        for chunk, score in zip(self.chunks, scores):
            if want and chunk.equipment and want not in {norm_code(e) for e in chunk.equipment}:
                continue
            ranked.append((score, chunk))
        ranked.sort(key=lambda x: x[0], reverse=True)
        best = ranked[0][0] if ranked else 0.0
        hits = [
            {
                "doc_id": c.doc_id,
                "type": c.doc_type,
                "ref": c.ref,
                "section": c.section[:120],
                "file": c.file,
                "score": round(s, 3),
                "text": c.text[:900],
            }
            for s, c in ranked[: max(1, top_k)]
            if s >= self.min_score
        ]
        return {
            "backend": self.backend,
            "min_score": self.min_score,
            "best_score": round(best, 3),
            "hits": hits,
        }


# ====================================================================
#  CLI: проверить поиск руками и подобрать порог
# ====================================================================

PROBES = [
    ("срок устранения критичных неисправностей насосов", "", True),
    ("какие инциденты были по насосу", "НМ-205", True),
    ("статус и типовые неисправности пресса", "П-7", True),
    ("в течение какого времени сообщить об инциденте", "", True),
    ("как оформить отпуск мастера смены", "", False),
    ("размер зарплаты и премии", "", False),
    ("рецепт борща", "", False),
]


def _show(res: dict) -> None:
    print(f"бэкенд={res['backend']}  порог={res['min_score']}  лучший score={res['best_score']}")
    if not res["hits"]:
        print("  (ничего выше порога — «в корпусе нет данных»)")
    for h in res["hits"]:
        first = h["text"].splitlines()[0][:90] if h["text"] else ""
        print(f"  {h['score']:.3f}  {h['ref']}  | {first}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Проверка поиска по корпусу ПромТеха")
    ap.add_argument("query", nargs="?")
    ap.add_argument("--equipment", default="")
    ap.add_argument("--backend", choices=["auto", "dense", "bm25"], default=None)
    ap.add_argument("--probe", action="store_true", help="прогнать контрольные запросы")
    args = ap.parse_args()

    r = Retriever(args.backend)
    print(f"Кусков в индексе: {len(r.chunks)}")
    if args.probe or not args.query:
        for q, eq, in_corpus in PROBES:
            print(f"\n[{'из корпуса' if in_corpus else 'ВНЕ корпуса'}] «{q}» {('('+eq+')') if eq else ''}")
            _show(r.search(q, eq))
    else:
        _show(r.search(args.query, args.equipment))


if __name__ == "__main__":
    main()
