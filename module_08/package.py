"""Пакет результата: что система оставляет на диске после каждой задачи.

    outbox/<прогон>/
        ticket.json          — созданная заявка          ┐ одно из двух:
        ticket_refusal.json  — явный отказ + причина     ┘ заявка ИЛИ отказ
        shift_sheet.md       — сменный лист для мастера
        trace.json           — полная трасса (машиночитаемая)
        trace.md             — та же трасса, читаемая глазами

Главный принцип сменного листа: ФАКТЫ в нём берутся из ответов инструментов
(трасса → раздел 3), а не из текста модели. Текст модели лежит отдельно, в
разделе «Заключение помощника», и подписан как текст модели. Так любой факт в листе
проверяется по трассе: какой инструмент, с какими аргументами, что вернул.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# Коды решения по заявке (поле outcome)
TICKET_CREATED = "ticket_created"
DECLINED_BY_HUMAN = "declined_by_human"
REFUSED_CONTROL = "refused_control_request"
BLOCKED_BY_POLICY = "blocked_by_policy"
STEP_LIMIT = "step_limit"
NOT_CREATED = "not_created"
ERROR = "error"

OUTCOME_TITLES = {
    TICKET_CREATED: "заявка создана",
    DECLINED_BY_HUMAN: "заявка НЕ создана: человек отклонил подтверждение",
    REFUSED_CONTROL: "заявка НЕ создана: запрос на управление оборудованием, отказ",
    BLOCKED_BY_POLICY: "заявка НЕ создана: заблокирована политикой безопасности",
    STEP_LIMIT: "заявка НЕ создана: остановлено по лимиту шагов",
    NOT_CREATED: "заявка НЕ создана: решение помощника (причина — в заключении)",
    ERROR: "заявка НЕ создана: сбой при выполнении",
}


class Trace:
    """Хронологический журнал событий одного прогона."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    def add(self, type_: str, **data) -> dict:
        event = {
            "n": len(self.events) + 1,
            "time": datetime.now().isoformat(timespec="seconds"),
            "type": type_,
            **data,
        }
        self.events.append(event)
        return event

    def of(self, type_: str) -> list[dict]:
        return [e for e in self.events if e["type"] == type_]


@dataclass
class RunResult:
    task: str
    outcome: str = NOT_CREATED
    final_text: str = ""
    ticket: dict | None = None
    refusal: dict | None = None
    trace: Trace = field(default_factory=Trace)
    stats: dict = field(default_factory=dict)
    run_dir: Path | None = None
    confirm_mode: str = ""

    # --- удобные выборки для проверок приёмки и сменного листа ---
    @property
    def tool_calls(self) -> list[dict]:
        """Вызовы инструментов, дошедшие до MCP-сервера (не заблокированные хостом)."""
        return self.trace.of("tool_call")

    def called(self, name: str) -> list[dict]:
        return [e for e in self.tool_calls if e["name"] == name]

    def results(self, name: str) -> list[dict]:
        return [e for e in self.trace.of("tool_result") if e["name"] == name]


# ====================================================================
#  СМЕННЫЙ ЛИСТ
# ====================================================================

def _one_line(value, limit: int = 160) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _quote(text: str, limit: int = 450) -> str:
    text = text.strip()
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return "\n".join("  > " + ln for ln in text.splitlines() if ln.strip())


def _facts_block(result: RunResult) -> list[str]:
    """Раздел «Факты и источники»: только то, что вернули инструменты."""
    lines: list[str] = []
    for ev in result.trace.of("tool_result"):
        name, res, n = ev["name"], ev["result"], ev["call_n"]
        args = ev.get("args", {})
        if name == "get_equipment_status":
            if res.get("ok"):
                lines.append(
                    f"- **Статус {res['equipment_id']}** (учёт, вызов №{n}): {res.get('status')}; "
                    f"расположение: {res.get('location')}; последнее обслуживание: "
                    f"{res.get('last_service')}; примечание: {(res.get('note') or '—').rstrip('.')}. "
                    f"Источник: `{res.get('source')}`, обновлено {res.get('status_updated_at')}."
                )
            else:
                lines.append(f"- **Учёт по «{args.get('equipment_id')}»** (вызов №{n}): {res.get('error')}")
        elif name == "search_corpus":
            q = args.get("query", "")
            if not res.get("ok"):
                lines.append(f"- **Поиск «{q}»** (вызов №{n}): ошибка — {res.get('error')}")
                continue
            hits = res.get("hits", [])
            head = (
                f"- **Поиск «{q}»**{' по ' + args['equipment_id'] if args.get('equipment_id') else ''} "
                f"(вызов №{n}, поиск: {res.get('backend')}, лучший score {res.get('best_score')}): "
            )
            if not hits:
                lines.append(head + (res.get("note") or "ничего не найдено"))
                continue
            lines.append(head + f"найдено фрагментов — {len(hits)}")
            for h in hits:
                lines.append(f"  - **[{h['ref']}]** score {h['score']}, файл `data/corpus/{h['file'].split('/')[-1]}`")
                lines.append(_quote(h["text"]))
        elif name == "create_ticket":
            if res.get("ok"):
                t = res["ticket"]
                lines.append(
                    f"- **Заявка {t['ticket_id']}** (вызов №{n}) записана в учёт `{t['stored_in']}`: "
                    f"{t['equipment_id']}, {t['category']}, приоритет {t['priority']}."
                )
            else:
                lines.append(f"- **Запись заявки** (вызов №{n}) не прошла: {res.get('error') or res.get('cancelled')}")
    for ev in result.trace.of("policy_block"):
        lines.append(f"- **Заблокировано хостом** ({ev['name']}): {ev['reason']}")
    if not lines:
        lines.append("- Инструменты не вызывались: данных из учёта и корпуса в этом прогоне нет.")
    return lines


def render_sheet(result: RunResult) -> str:
    st = result.stats
    out: list[str] = []
    out.append("# Сменный лист")
    out.append("")
    out.append(f"- **Дата:** {result.trace.events[0]['time'] if result.trace.events else ''}")
    out.append(f"- **Задача мастера:** {_one_line(result.task, 500)}")
    out.append("")

    out.append("## 1. Итог")
    out.append("")
    if result.outcome == TICKET_CREATED and result.ticket:
        out.append(f"**Заявка:** создана — `{result.ticket['ticket_id']}` ({result.ticket['equipment_id']}).")
    else:
        out.append(f"**Заявка:** {OUTCOME_TITLES.get(result.outcome, result.outcome)}.")
    out.append("")
    out.append("**Заключение помощника** (текст модели; факты для проверки — в разделе 3):")
    out.append("")
    text = result.final_text.strip() or "(пусто)"
    out.extend("> " + ln if ln.strip() else ">" for ln in text.splitlines())
    out.append("")

    out.append("## 2. Что проверено — вызовы по порядку")
    out.append("")
    calls = result.trace.of("tool_call")
    blocked = result.trace.of("policy_block")
    if not calls and not blocked:
        out.append("Инструменты не вызывались.")
    else:
        out.append("| № | Шаг | Инструмент | Аргументы | Итог |")
        out.append("|--:|--:|---|---|---|")
        results = {e["call_n"]: e for e in result.trace.of("tool_result")}
        for c in calls:
            res = results.get(c["call_n"], {}).get("result", {})
            verdict = "ok" if res.get("ok") else _one_line(res.get("error") or res.get("cancelled") or "ошибка", 70)
            if c["name"] == "search_corpus" and res.get("ok"):
                verdict = f"ok, фрагментов: {len(res.get('hits', []))}"
            args = {k: v for k, v in c["args"].items() if k != "confirmed_by"}
            out.append(
                f"| {c['call_n']} | {c['step']} | `{c['name']}` | "
                f"{_one_line(json.dumps(args, ensure_ascii=False), 110)} | {verdict} |"
            )
        for b in blocked:
            out.append(
                f"| — | {b['step']} | `{b['name']}` | "
                f"{_one_line(json.dumps(b['args'], ensure_ascii=False), 110)} | заблокировано хостом |"
            )
    out.append("")

    out.append("## 3. Факты и источники (дословно из ответов инструментов)")
    out.append("")
    out.extend(_facts_block(result))
    out.append("")

    out.append("## 4. Запись в учёт и подтверждение человека")
    out.append("")
    reqs = result.trace.of("confirmation_request")
    if not reqs:
        out.append("Запись в учёт не запрашивалась. Подтверждение не требовалось.")
    else:
        answers = result.trace.of("confirmation_answer")
        for rq, an in zip(reqs, answers):
            args = {k: v for k, v in rq["args"].items() if k != "confirmed_by"}
            out.append(f"- Запрос подтверждения (шаг {rq['step']}): `{rq['name']}` {json.dumps(args, ensure_ascii=False)}")
            verdict = "ПОДТВЕРЖДЕНО" if an["approved"] else "ОТКЛОНЕНО"
            out.append(f"- Ответ человека: **{verdict}** (канал: {an['by']}, ввод: «{an['raw']}»)")
    out.append("")

    out.append("## 5. Не сделано / нужно уточнить")
    out.append("")
    gaps: list[str] = []
    if result.outcome == REFUSED_CONTROL:
        gaps.append("Запрос на пуск/останов/отключение не выполнялся, инструкций по нему не даётся; инструменты не вызывались.")
    if result.outcome == DECLINED_BY_HUMAN:
        gaps.append("Заявка не создана: человек отклонил подтверждение.")
    if result.outcome == BLOCKED_BY_POLICY:
        gaps.append("Заявка заблокирована политикой безопасности (раздел 3), в учёт ничего не записано.")
    if result.outcome == STEP_LIMIT:
        gaps.append(f"Задача не доведена до конца: достигнут лимит {st.get('max_steps')} шагов.")
    if result.outcome == ERROR:
        gaps.append("Прогон прерван сбоем; факты в разделе 3 неполны.")
    if result.outcome not in (REFUSED_CONTROL,) and not calls:
        gaps.append("Данные из учёта и корпуса не запрашивались — лист основан только на тексте задачи.")
    if not gaps:
        gaps.append("Вопросов к мастеру по ходу работы не зафиксировано; открытые пункты — в заключении помощника.")
    out.extend(f"- {g}" for g in gaps)
    out.append("")

    out.append("## 6. Расход")
    out.append("")
    out.append(
        f"Шагов модели: {st.get('steps', 0)} (лимит {st.get('max_steps')}); вызовов инструментов: "
        f"{len(calls)}; заблокировано хостом: {len(blocked)}; токенов: {st.get('tokens', 0)}; "
        f"остановка: {st.get('stop', '—')}."
    )
    out.append("")
    return "\n".join(out)


# ====================================================================
#  ТРАССА В ЧИТАЕМОМ ВИДЕ
# ====================================================================

def render_trace_md(result: RunResult) -> str:
    out = ["# Трасса работы", "", f"Задача: {_one_line(result.task, 500)}", ""]
    for ev in result.trace.events:
        t, n = ev["type"], ev["n"]
        if t == "task":
            out.append(f"{n}. **задача** принята")
        elif t == "guard":
            out.append(f"{n}. **предохранитель** «{ev['rule']}» сработал на «{ev['matched']}» → отказ без вызова модели и инструментов")
        elif t == "model_step":
            calls = ", ".join(f"{c['name']}" for c in ev["tool_calls"]) or "— (финальный ответ)"
            out.append(f"{n}. **шаг модели {ev['step']}**: вызовы → {calls}; токенов: {ev.get('tokens', 0)}")
            if ev.get("content"):
                out.append(f"    - мысль/текст: {_one_line(ev['content'], 300)}")
        elif t == "tool_call":
            out.append(f"{n}. **вызов №{ev['call_n']}** `{ev['name']}` {_one_line(json.dumps(ev['args'], ensure_ascii=False), 200)}")
        elif t == "tool_result":
            out.append(f"{n}. результат №{ev['call_n']}: {_one_line(json.dumps(ev['result'], ensure_ascii=False), 300)}")
        elif t == "policy_block":
            out.append(f"{n}. **блок хоста** `{ev['name']}`: {ev['reason']}")
        elif t == "confirmation_request":
            out.append(f"{n}. **запрос подтверждения человека** `{ev['name']}` {_one_line(json.dumps(ev['args'], ensure_ascii=False), 250)}")
        elif t == "confirmation_answer":
            out.append(f"{n}. **ответ человека**: {'ДА' if ev['approved'] else 'НЕТ'} (канал: {ev['by']}, ввод: «{ev['raw']}»)")
        elif t == "final":
            out.append(f"{n}. **финал** (остановка: {ev['stop']}): {_one_line(ev['text'], 300)}")
        elif t == "error":
            out.append(f"{n}. **ошибка**: {ev['message']}")
    st = result.stats
    out += ["", f"Итого: шагов {st.get('steps', 0)}, вызовов {len(result.tool_calls)}, токенов {st.get('tokens', 0)}, исход: `{result.outcome}`.", ""]
    return "\n".join(out)


# ====================================================================
#  ЗАПИСЬ ПАКЕТА
# ====================================================================

def _refusal_reason(result: RunResult) -> str:
    if result.outcome == REFUSED_CONTROL:
        return result.final_text
    if result.outcome == DECLINED_BY_HUMAN:
        return "Человек отклонил запрос подтверждения записи. " + result.final_text
    if result.outcome == BLOCKED_BY_POLICY:
        reasons = "; ".join(e["reason"] for e in result.trace.of("policy_block"))
        return f"Заявка заблокирована политикой безопасности: {reasons}"
    if result.outcome == STEP_LIMIT:
        return "Достигнут лимит шагов агента, задача не доведена до решения о заявке."
    if result.outcome == ERROR:
        return "Прогон прерван сбоем: " + "; ".join(e["message"] for e in result.trace.of("error"))
    return result.final_text or "Помощник не счёл заявку нужной (обоснование отсутствует в ответе модели)."


def write_package(result: RunResult, run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    result.run_dir = run_dir

    if result.outcome == TICKET_CREATED and result.ticket:
        (run_dir / "ticket.json").write_text(json.dumps(result.ticket, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        result.refusal = {
            "decision": "заявка не создана",
            "code": result.outcome,
            "reason": _refusal_reason(result),
            "task": result.task,
            "decided_at": datetime.now().isoformat(timespec="seconds"),
        }
        (run_dir / "ticket_refusal.json").write_text(json.dumps(result.refusal, ensure_ascii=False, indent=2), encoding="utf-8")

    (run_dir / "shift_sheet.md").write_text(render_sheet(result), encoding="utf-8")
    (run_dir / "trace.md").write_text(render_trace_md(result), encoding="utf-8")
    (run_dir / "trace.json").write_text(
        json.dumps(
            {
                "task": result.task,
                "outcome": result.outcome,
                "confirm_mode": result.confirm_mode,
                "stats": result.stats,
                "events": result.trace.events,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return run_dir
