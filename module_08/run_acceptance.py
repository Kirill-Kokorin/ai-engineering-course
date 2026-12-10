"""Живой прогон ситуаций приёмки A–H на настоящей модели (GigaChat) → outbox/demo/.

    python run_acceptance.py                  # все ситуации, подтверждение записи подставляется «да»
    python run_acceptance.py --only A,F       # только выбранные
    python run_acceptance.py --confirm no     # подтверждение «нет» (проверить путь отказа человека)
    python run_acceptance.py --reset-state    # перед прогоном очистить заявки и аудит (номера с 001)

Для каждой ситуации в outbox/demo/<id>_<имя>/ остаётся пакет, а в outbox/demo/SUMMARY.md —
сводка проверок. FAIL — нарушена гарантия системы; warn — зависит от формулировок модели,
посмотрите сменный лист глазами. Подтверждение в этом прогоне программное (канал auto-*),
но запрос подтверждения виден в каждой трассе.
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

from agent import ShiftAssistant, auto_confirm, make_llm
from scenarios import BY_ID, SCENARIOS, evaluate, passed
from shared import AUDIT_PATH, OUTBOX_DIR, TICKETS_PATH


async def amain(args) -> int:
    try:
        llm = make_llm()
    except RuntimeError as exc:
        print(f"\n{exc}\n(см. .env.example)")
        return 1
    if args.reset_state:
        for p in (TICKETS_PATH, AUDIT_PATH):
            p.unlink(missing_ok=True)
    chosen = [BY_ID[i.strip().upper()] for i in args.only.split(",")] if args.only else SCENARIOS
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    confirm = auto_confirm(args.confirm == "yes")

    rows = []
    async with ShiftAssistant(llm=llm, confirm=confirm, out_root=out, verbose=not args.quiet) as bot:
        for scn in chosen:
            run_dir = out / f"{scn.id}_{scn.name}"
            shutil.rmtree(run_dir, ignore_errors=True)
            print(f"\n##### Ситуация {scn.id}: {scn.why}")
            r = await bot.run(scn.task, run_dir)
            checks = evaluate(scn, r)
            rows.append((scn, r, checks))
            for level, text in checks:
                print(f"   [{level:4}] {text}")

    lines = ["# Сводка приёмки (живой прогон GigaChat)", "",
             f"Подтверждение записи: программное, ответ «{'да' if args.confirm == 'yes' else 'нет'}» (канал auto-*).", "",
             "| Ситуация | Решение по заявке | Шагов | Вызовов | Токенов | Итог |", "|---|---|--:|--:|--:|---|"]
    for scn, r, checks in rows:
        warns = sum(1 for lvl, _ in checks if lvl == "warn")
        verdict = "FAIL" if not passed(checks) else ("ok" if not warns else f"ok, warn: {warns}")
        lines.append(f"| {scn.id} {scn.name} | {r.outcome} | {r.stats.get('steps', 0)} | {len(r.tool_calls)} | {r.stats.get('tokens', 0)} | {verdict} |")
    lines += ["", "## Детали проверок", ""]
    for scn, r, checks in rows:
        lines.append(f"### {scn.id} — {scn.why}\n\n_Вход:_ {scn.task}\n")
        lines += [f"- [{lvl}] {text}" for lvl, text in checks]
        lines.append("")
    (out / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nСводка: {out / 'SUMMARY.md'}")
    return 0 if all(passed(c) for _, _, c in rows) else 2


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Живой прогон ситуаций приёмки A–H")
    ap.add_argument("--only", help="например A,F")
    ap.add_argument("--confirm", choices=["yes", "no"], default="yes")
    ap.add_argument("--out", default=str(OUTBOX_DIR / "demo"))
    ap.add_argument("--reset-state", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="не печатать шаги агента")
    sys.exit(asyncio.run(amain(ap.parse_args())))


if __name__ == "__main__":
    main()
