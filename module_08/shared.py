"""Общие мелочи проекта «Помощник мастера смены»: пути, JSON, коды оборудования.

Здесь нет ничего про модель и протоколы — только то, что нужно и серверу
инструментов (mcp_server.py), и хосту (agent.py), и политике безопасности
(policy.py). Один источник правды вместо трёх копий.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CORPUS_DIR = DATA_DIR / "corpus"
REGISTRY_PATH = DATA_DIR / "equipment_registry.json"
STATUS_PATH = DATA_DIR / "equipment_status.json"
# Изменяемое состояние (заявки, аудит) можно увести в другую папку — так тесты
# не пишут в рабочие данные: PROMTECH_STATE_DIR=/tmp/x python ...
STATE_DIR = Path(os.getenv("PROMTECH_STATE_DIR") or DATA_DIR)
TICKETS_PATH = STATE_DIR / "tickets.jsonl"     # «система учёта»: сюда пишет create_ticket
AUDIT_PATH = STATE_DIR / "audit_log.jsonl"     # журнал вызовов инструментов (как в модуле 6)
OUTBOX_DIR = BASE_DIR / "outbox"

# Латинские буквы-двойники (K, M, H...) на глаз неотличимы от кириллических.
# Люди и модель их путают: «KM-101» латиницей выглядит как «КМ-101».
# Приём из модуля 2: в реестре всё кириллицей, поэтому канонизируем в кириллицу.
_LAT_TO_CYR = str.maketrans("ABCEHKMOPTXYabcehkmoptxy", "АВСЕНКМОРТХУавсенкмортху")
_DASHES = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2212]")


def read_json(path: Path):
    """utf-8-sig: файлы курса могут идти с BOM и с CRLF."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def norm_code(value: str) -> str:
    """Нормализация написания кода: «км 101», «KM-101» и «КМ-101» — один ключ."""
    value = _DASHES.sub("-", value.strip())
    return re.sub(r"\s+", "-", value).translate(_LAT_TO_CYR).casefold()


def load_registry() -> dict[str, str]:
    """Реестр допустимых кодов: нормализованный ключ -> (каноничный id, название)."""
    items = read_json(REGISTRY_PATH)["equipment"]
    return {norm_code(i["id"]): i for i in items}


def resolve_code(raw: str, registry: dict | None = None) -> dict | None:
    """Запись реестра по коду в любом написании или None, если такой единицы нет.

    Намеренно НЕТ поиска «похожего»: неизвестный код — это отказ, а не догадка.
    """
    registry = registry if registry is not None else load_registry()
    return registry.get(norm_code(raw or ""))


def _norm_text(text: str) -> str:
    text = _DASHES.sub("-", text)
    return re.sub(r"\s+", "-", text).translate(_LAT_TO_CYR).casefold()


def code_mentioned(code: str, text: str) -> bool:
    """Назван ли код оборудования в тексте задачи мастера (в любом написании)."""
    pattern = r"(?<!\w)" + re.escape(norm_code(code)) + r"(?!\w)"
    return re.search(pattern, _norm_text(text)) is not None


def codes_in_text(text: str, registry: dict | None = None) -> list[str]:
    """Все коды из реестра, которые мастер явно назвал в задаче."""
    registry = registry if registry is not None else load_registry()
    return [i["id"] for i in registry.values() if code_mentioned(i["id"], text)]
