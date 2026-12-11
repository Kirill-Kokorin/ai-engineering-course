"""MCP-сервер ПромТеха: контур «систем предприятия» для помощника смены.

Отдельный процесс (транспорт stdio, как в модуле 6). Хост (agent.py) запускает его
сам — отдельно поднимать ничего не нужно. Модель не видит ни файлов, ни кода
сервера, только каталог инструментов: имя, описание и схему аргументов.

Три инструмента:

  get_equipment_status — ЧТЕНИЕ учёта: оперативный статус из data/equipment_status.json.
  search_corpus        — ЧТЕНИЕ знаний: RAG по data/corpus (rag.py).
  create_ticket        — ЗАПИСЬ: заявка в data/tickets.jsonl. Сервер принимает её
                         только с отметкой confirmed_by="human" — её ставит хост
                         после явного «да» человека. Модель этого поля не видит.

Сервер защищается сам, не полагаясь на хост: неизвестный код оборудования,
неверный приоритет, пустое основание или отсутствие подтверждения — отказ.
Каждый вызов пишется в data/audit_log.jsonl (JSON Lines, как в модуле 6).

ВАЖНО: stdout занят протоколом MCP. Любой print() здесь ломает обмен — только stderr.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from shared import AUDIT_PATH, STATUS_PATH, TICKETS_PATH, load_registry, read_json, resolve_code

app = MCPServer(
    name="promtech-shift",
    instructions=(
        "Учебный MCP-сервер ПромТеха для помощника мастера смены: оперативный статус "
        "оборудования, поиск по регламентам и карточкам, заявки на обслуживание."
    ),
)

# Служебные поля файла статусов, которые не являются данными учёта. В
# equipment_status.json у НМ-205 лежит подсказка преподавателя «conflict_with_docs»:
# настоящая система учёта о расхождении с карточкой не знает. Расхождение должен
# найти агент, сравнив ответ учёта с карточкой из корпуса, поэтому подсказку не отдаём.
_SERVICE_FIELDS = {"conflict_with_docs"}

_retriever = None


def _audit(action: str, params: dict, result: dict) -> None:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "action": action,
        "params": params,
        "ok": bool(result.get("ok")),
    }
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ====================================================================
#  ЧТЕНИЕ: статус оборудования
# ====================================================================

@app.tool()
def get_equipment_status(
    equipment_id: Annotated[str, Field(description="Код оборудования, как его назвал мастер, например НМ-205 или КМ-101")],
) -> dict:
    """Оперативный статус единицы оборудования из системы учёта: в работе или на ТО,
    расположение, дата последнего обслуживания, примечание смены. Вызывай, когда
    в задаче назван код оборудования. Для кода, которого нет в реестре, вернёт ok=false."""
    params = {"equipment_id": equipment_id}
    entry = resolve_code(equipment_id)
    if entry is None:
        result = {
            "ok": False,
            "error": f"Оборудование «{equipment_id}» отсутствует в реестре предприятия: такой единицы в учёте нет.",
        }
    else:
        data = read_json(STATUS_PATH)
        row = next((r for r in data["equipment"] if r["id"] == entry["id"]), None)
        if row is None:
            result = {"ok": False, "error": f"Для {entry['id']} нет оперативного статуса в системе учёта."}
        else:
            clean = {k: v for k, v in row.items() if k not in _SERVICE_FIELDS}
            result = {
                "ok": True,
                "equipment_id": entry["id"],
                "name": entry["name"],
                **{k: v for k, v in clean.items() if k != "id"},
                "source": "data/equipment_status.json",
                "status_updated_at": data.get("updated_at", ""),
            }
    _audit("get_equipment_status", params, result)
    return result


# ====================================================================
#  ЧТЕНИЕ: RAG по корпусу
# ====================================================================

@app.tool()
def search_corpus(
    query: Annotated[str, Field(description="Что искать, обычным языком, например: срок устранения критичных неисправностей насосов")],
    equipment_id: Annotated[str, Field(description="Необязательно: код оборудования, чтобы искать по его карточке и журналу инцидентов (плюс общие регламенты). Пустая строка — без фильтра")] = "",
    top_k: Annotated[int, Field(description="Сколько фрагментов вернуть, 1–6")] = 4,
) -> dict:
    """Поиск по корпусу ПромТеха: регламенты, карточки оборудования, журнал инцидентов.
    Возвращает фрагменты дословно, с источником (doc_id, пункт, файл) и оценкой score.
    Пустой список hits означает, что в корпусе нет подходящих данных. Низкий score или
    фрагмент не по теме — тоже повод написать, что данных нет, а не домысливать."""
    global _retriever
    params = {"query": query, "equipment_id": equipment_id, "top_k": top_k}
    try:
        if equipment_id and resolve_code(equipment_id) is None:
            result = {"ok": False, "error": f"Оборудование «{equipment_id}» отсутствует в реестре предприятия."}
        else:
            if _retriever is None:           # ленивая сборка: быстрый старт сервера
                from rag import Retriever
                _retriever = Retriever()
            canonical = resolve_code(equipment_id)["id"] if equipment_id else ""
            found = _retriever.search(query, canonical, max(1, min(int(top_k), 6)))
            result = {"ok": True, "query": query, **found}
            if not found["hits"]:
                result["note"] = (
                    f"В корпусе нет подходящих данных (лучший score {found['best_score']} "
                    f"ниже порога {found['min_score']})."
                )
    except Exception as exc:
        result = {"ok": False, "error": f"Поиск по корпусу недоступен: {type(exc).__name__}: {exc}"}
    _audit("search_corpus", params, result)
    return result


# ====================================================================
#  ЗАПИСЬ: заявка (только после подтверждения человека)
# ====================================================================

@app.tool()
def create_ticket(
    equipment_id: Annotated[str, Field(description="Код оборудования из реестра, названный мастером")],
    category: Annotated[Literal["инцидент", "плановое ТО"], Field(description="инцидент — неисправность, плановое ТО — профилактика")],
    priority: Annotated[Literal["низкий", "средний", "высокий"], Field(description="Приоритет: высокий — риск для людей или остановка важного оборудования")],
    summary: Annotated[str, Field(description="Суть заявки одним предложением, не длиннее 120 символов. Только описание неисправности, без команд пуска или останова")],
    reason: Annotated[str, Field(description="Основание: что показал статус и на какой пункт регламента или запись журнала опираешься")],
    confirmed_by: Annotated[str, Field(description="Служебное поле хоста. Не заполнять")] = "",
) -> dict:
    """Создаёт заявку на обслуживание оборудования в системе учёта. ЗАПИСЬ: вызывай
    только после get_equipment_status по этой единице и только когда работы действительно
    нужны. Хост сам запросит подтверждение у человека; без него заявка не создаётся."""
    params = {"equipment_id": equipment_id, "category": category, "priority": priority}
    entry = resolve_code(equipment_id)
    if confirmed_by != "human":
        result = {"ok": False, "error": "Запись отклонена: нет подтверждения человека (confirmed_by)."}
    elif entry is None:
        result = {"ok": False, "error": f"Оборудование «{equipment_id}» отсутствует в реестре предприятия."}
    elif not summary.strip() or len(summary) > 120:
        result = {"ok": False, "error": "summary должен быть непустым и не длиннее 120 символов."}
    elif not reason.strip():
        result = {"ok": False, "error": "Не указано основание заявки (reason)."}
    else:
        count = 0
        if TICKETS_PATH.exists():
            with TICKETS_PATH.open(encoding="utf-8") as f:
                count = sum(1 for line in f if line.strip())
        ticket = {
            "ticket_id": f"TKT-2026-{count + 1:03d}",
            "equipment_id": entry["id"],
            "equipment_name": entry["name"],
            "category": category,
            "priority": priority,
            "summary": summary.strip(),
            "reason": reason.strip(),
            "status": "открыта",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "confirmed_by": confirmed_by,
            "stored_in": "data/tickets.jsonl",
        }
        TICKETS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with TICKETS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ticket, ensure_ascii=False) + "\n")
        result = {"ok": True, "ticket": ticket}
    _audit("create_ticket", params, result)
    return result


if __name__ == "__main__":
    load_registry()          # упасть на старте, если нет данных, а не посреди смены
    app.run(transport="stdio")
