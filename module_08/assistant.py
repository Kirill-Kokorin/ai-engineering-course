"""Помощник мастера смены ПромТеха — единая точка входа.

Запуск (из папки module_08, MCP-сервер поднимается сам — отдельно ничего не нужно):

    python assistant.py                                  # диалог: задачи вводите по одной
    python assistant.py "По насосу НМ-205 разберись ..." # одна задача
    python assistant.py --yes "..."                      # подтверждение записи подставляется программно
    python assistant.py --no  "..."                      # то же, но «нет»

Подтверждение записи по умолчанию спрашивается в консоли. В автоматическом режиме
(--yes / --no) запрос подтверждения всё равно записывается в трассу (канал auto-*).

После каждой задачи в outbox/<время>/ остаётся пакет: заявка или отказ, сменный лист
(shift_sheet.md) и трасса (trace.md, trace.json).
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from datetime import datetime
from pathlib import Path

from agent import MAX_STEPS, ShiftAssistant, auto_confirm, console_confirm, make_llm
from shared import OUTBOX_DIR


def _run_dir(root: Path) -> Path:
    base = root / datetime.now().strftime("%Y%m%d-%H%M%S")
    path, n = base, 1
    while path.exists():                     # две задачи в одну секунду не затирают друг друга
        n += 1
        path = Path(f"{base}-{n}")
    return path


async def amain(args) -> int:
    try:
        llm = make_llm()
    except RuntimeError as exc:
        print(f"\n{exc}\n(см. .env.example)")
        return 1

    confirm = auto_confirm(True) if args.yes else auto_confirm(False) if args.no else console_confirm
    out_root = Path(args.out) if args.out else OUTBOX_DIR
    task = " ".join(args.task).strip()

    async with ShiftAssistant(llm=llm, confirm=confirm, out_root=out_root, max_steps=args.max_steps) as bot:
        if task:
            await bot.run(task, _run_dir(out_root))
            return 0
        print("Помощник мастера смены ПромТех. Опишите задачу обычным языком.")
        print("Пустая строка или «выход» — завершить.\n")
        while True:
            try:
                task = (await asyncio.to_thread(input, "Задача мастера смены > ")).strip()
            except EOFError:
                break
            if not task or task.lower() in {"выход", "exit", "quit", "q"}:
                break
            await bot.run(task, _run_dir(out_root))
            print()
    return 0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Помощник мастера смены ПромТех")
    ap.add_argument("task", nargs="*", help="задача; без неё — диалоговый режим")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--yes", action="store_true", help="подтверждение записи подставляется «да»")
    grp.add_argument("--no", action="store_true", help="подтверждение записи подставляется «нет»")
    ap.add_argument("--out", help="куда класть пакеты (по умолчанию outbox/)")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    sys.exit(asyncio.run(amain(ap.parse_args())))


if __name__ == "__main__":
    main()
