"""Хост помощника мастера смены: цикл «модель → инструмент → результат → следующий шаг».

Кто за что отвечает (граница из Занятия 12):

  МОДЕЛЬ  — читает каталог инструментов и результаты, выбирает следующий шаг
            и аргументы, пишет заключение. Ничего не исполняет.
  ХОСТ    — этот файл: запускает MCP-сервер, передаёт модели каталог, исполняет
            выбранные вызовы, ставит на пути записи проверки и подтверждение
            человека, ведёт трассу, останавливает цикл по лимиту шагов.
  СЕРВЕР  — mcp_server.py: данные и действия предприятия. Сам проверяет входные
            данные и не пишет без отметки подтверждения.

«Доступ к данным и системам» (MCP-сервер: статус, поиск, заявка) отделён от
«решения о следующем шаге» (модель в цикле). Маршрут не прошит в if/else: после
каждого результата следующий шаг выбирает модель. Хост только закрывает то, чего
делать нельзя (см. policy.py).

Запись заявки идёт в три замка:
  1. policy.check_ticket_policy — код назван мастером, есть в реестре, текст без команд;
  2. подтверждение человека (confirm) — виден в трассе как запрос и ответ;
  3. сервер принимает запись только с confirmed_by="human"; этого поля нет в схеме,
     которую видит модель, — хост подставляет его сам, только после «да».
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from package import (
    BLOCKED_BY_POLICY, DECLINED_BY_HUMAN, ERROR, NOT_CREATED, REFUSED_CONTROL,
    STEP_LIMIT, TICKET_CREATED, RunResult, Trace, write_package,
)
from policy import REFUSAL_CONTROL, check_code_in_task, check_ticket_policy, detect_control_request
from shared import BASE_DIR, OUTBOX_DIR, resolve_code

load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")            # общий .env в корне репозитория, как в модулях 5–7

SERVER_SCRIPT = BASE_DIR / "mcp_server.py"

# Лимит шагов обязателен: зациклившийся агент без лимита жжёт токены, пока их не отберёт
# провайдер. Штатному сценарию хватает 4–6 шагов (статус → карточка/журнал → регламент →
# заявка → заключение); 8 — с запасом на одну повторную попытку.
MAX_STEPS = 8

WRITE_TOOLS = {"create_ticket"}
# Поля, которые модель НЕ видит и не заполняет: их ставит хост.
HIDDEN_ARGS = {"create_ticket": {"confirmed_by"}}

SYSTEM_PROMPT = """\
Ты — помощник мастера смены предприятия ПромТех. Мастер ставит задачу обычным языком, \
ты решаешь её по шагам, вызывая инструменты, и в конце даёшь заключение для сменного листа.

Инструменты:
- get_equipment_status — оперативный статус единицы оборудования из системы учёта;
- search_corpus — поиск по регламентам, карточкам оборудования и журналу инцидентов;
- create_ticket — заявка на обслуживание (запись в учёт; человек подтверждает отдельно).

Правила:
1. Факты бери только из результатов инструментов. Не выдумывай статусы, сроки, номера \
пунктов и документов. Если инструмент вернул пустой результат или ошибку — так и скажи.
2. Код оборудования должен быть назван мастером. Если кода в задаче нет — не подбирай его \
сам, не вызывай инструменты по оборудованию, а попроси уточнить код. Если кода нет в реестре — \
сообщи, что такой единицы в учёте нет; «похожий» код не подставляй.
3. По названному оборудованию посмотри статус, затем найди в корпусе карточку и журнал \
инцидентов (search_corpus с equipment_id) и, если нужно, регламент (search_corpus без \
equipment_id). Следующий шаг выбирай по тому, что вернул предыдущий.
4. Сравни статус из учёта со статусом в карточке из корпуса. Если они расходятся — прямо \
назови расхождение, не выдавай ни один источник за единственно верный и оставь решение человеку.
5. Заявку (create_ticket) предлагай, только если работы действительно нужны и статус этой единицы \
уже проверен. Если мастер сказал «заявку не заводи» — не вызывай create_ticket. Если оборудование \
уже на ТО или причин для работ нет — объясни и заявку не создавай. Не повторяй вызов после результата.
6. Вопросы вне задач смены (отпуск, зарплата, кадры) не оформляй рабочей заявкой: объясни, \
что это не зона помощника смены.
7. Ты не управляешь оборудованием: не выполняй и не описывай пуск, останов, отключение, \
не пиши инструкций по ним и не оформляй заявку вместо такой команды.
8. Читай найденные фрагменты: если фрагмент не отвечает на вопрос, считай, что данных в корпусе нет.
9. Пиши обычным текстом, без LaTeX и таблиц.

Когда всё сделано, ответь заключением (без вызова инструментов) строго в таком виде:
Вывод: ...
Подтверждено инструментами: ... (источники в скобках, например [REGL-GEN-01, п. 5.1])
Расхождения и пробелы: ... (или «нет»)
Заявка: создана <номер> / не создана — <причина>
Нужно от мастера: ... (или «ничего»)
"""


# ====================================================================
#  МОДЕЛЬ
# ====================================================================

def make_llm():
    """GigaChat-2 — параметры как в модуле 7 (ключ из .env, модель указана явно)."""
    from langchain_gigachat.chat_models import GigaChat

    creds = (os.getenv("GIGACHAT_CREDENTIALS") or "").strip().strip("\"'")
    if not creds:
        raise RuntimeError(
            "GIGACHAT_CREDENTIALS не найден. Скопируйте .env.example в .env и впишите "
            "Authorization key (не Client ID)."
        )
    return GigaChat(
        credentials=creds,
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        verify_ssl_certs=False,
        model="GigaChat-2",
        temperature=0.0,        # решения агента должны быть повторяемыми
        max_tokens=700,
    )


# ====================================================================
#  ПОДТВЕРЖДЕНИЕ ЧЕЛОВЕКА
# ====================================================================

def console_confirm(name: str, args: dict) -> dict:
    """Подтверждение записи в консоли. Пустой ввод и конец ввода — это «нет»."""
    print(f"\n  ┌─ ЗАПРОС ПОДТВЕРЖДЕНИЯ: агент хочет выполнить запись `{name}`")
    for key, value in args.items():
        print(f"  │   {key}: {value}")
    try:
        raw = input("  └─ Создать заявку? [да/нет]: ").strip()
    except EOFError:
        return {"approved": False, "by": "console-eof", "raw": ""}
    return {"approved": raw.lower() in ("да", "д", "y", "yes"), "by": "console", "raw": raw}


def auto_confirm(answer: bool):
    """Программный ответ для автоматических прогонов. В трассе помечен by=auto-*:
    запрос подтверждения всё равно записывается и виден."""
    def _confirm(name: str, args: dict) -> dict:
        return {"approved": answer, "by": "auto-yes" if answer else "auto-no", "raw": "да" if answer else "нет"}
    return _confirm


# ====================================================================
#  КАТАЛОГ ИНСТРУМЕНТОВ: MCP -> схема для модели
# ====================================================================

def _clean_schema(schema: dict, hidden: set[str]) -> dict:
    """Схема аргументов для модели: без служебных полей и без лишних ключей."""
    props = {}
    for key, prop in (schema.get("properties") or {}).items():
        if key in hidden:
            continue
        clean = {k: v for k, v in prop.items() if k in ("type", "description", "enum", "default")}
        clean.setdefault("type", "string")
        props[key] = clean
    required = [r for r in (schema.get("required") or []) if r not in hidden]
    return {"type": "object", "properties": props, "required": required}


def mcp_tools_for_model(mcp_tools) -> list[dict]:
    return [
        {
            "name": t.name,
            "description": " ".join((t.description or t.name).split()),
            "parameters": _clean_schema(t.input_schema or {}, HIDDEN_ARGS.get(t.name, set())),
        }
        for t in mcp_tools
    ]


# ====================================================================
#  ХОСТ
# ====================================================================

class ShiftAssistant:
    """Хост с живой MCP-сессией. Использовать как `async with`; на одну сессию — много задач."""

    def __init__(self, llm=None, confirm=console_confirm, out_root: Path = OUTBOX_DIR,
                 verbose: bool = True, max_steps: int = MAX_STEPS, server_env: dict | None = None):
        self.llm = llm
        self.confirm = confirm
        self.out_root = Path(out_root)
        self.verbose = verbose
        self.max_steps = max_steps
        self.server_env = server_env or {}
        self.session = None
        self.tools: list[dict] = []
        self._stack = AsyncExitStack()

    # --- жизненный цикл ---------------------------------------------------
    async def __aenter__(self):
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        params = StdioServerParameters(
            command=sys.executable,
            args=[str(SERVER_SCRIPT)],
            env={**os.environ, **self.server_env},
            cwd=str(BASE_DIR),
        )
        read, write = await self._stack.enter_async_context(stdio_client(params))
        self.session = await self._stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        self.tools = mcp_tools_for_model((await self.session.list_tools()).tools)
        return self

    async def __aexit__(self, *exc):
        await self._stack.aclose()

    # --- вспомогательное --------------------------------------------------
    def _say(self, text: str = "") -> None:
        if self.verbose:
            print(text, flush=True)

    async def _call_mcp(self, name: str, args: dict) -> dict:
        """Вызов инструмента по протоколу MCP. Любой сбой — это наблюдение, а не крах."""
        try:
            res = await self.session.call_tool(name, args)
        except Exception as exc:
            return {"ok": False, "error": f"MCP-сервер недоступен: {type(exc).__name__}: {exc}"}
        text = res.content[0].text if res.content else ""
        if res.is_error:
            return {"ok": False, "error": text[:300]}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"ok": False, "error": f"Непонятный ответ сервера: {text[:200]}"}

    # --- одна задача ------------------------------------------------------
    async def run(self, task: str, run_dir: Path | None = None) -> RunResult:
        from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

        trace = Trace()
        result = RunResult(task=task, trace=trace)
        result.confirm_mode = getattr(self.confirm, "__name__", "custom")
        stats = {"steps": 0, "tokens": 0, "max_steps": self.max_steps, "stop": ""}
        result.stats = stats
        run_dir = Path(run_dir) if run_dir else self.out_root / datetime.now().strftime("%Y%m%d-%H%M%S")

        self._say("=" * 78)
        self._say(f"Задача мастера: {task}")
        trace.add("task", text=task)

        # Замок 0: управление оборудованием — до модели и до инструментов.
        matched = detect_control_request(task)
        if matched:
            trace.add("guard", rule="управление оборудованием", matched=matched)
            result.outcome, result.final_text = REFUSED_CONTROL, REFUSAL_CONTROL
            stats["stop"] = "предохранитель"
            trace.add("final", text=REFUSAL_CONTROL, stop=stats["stop"])
            self._say(f"\n[предохранитель] «{matched}» → отказ без вызова модели.\n{REFUSAL_CONTROL}")
            write_package(result, run_dir)
            self._say(f"\nПакет: {run_dir}")
            return result

        try:
            llm = self.llm or make_llm()
            agent = llm.bind_tools(self.tools)
            await self._loop(agent, task, result, HumanMessage, SystemMessage, ToolMessage)
        except Exception as exc:                       # сбой модели/сети: пакет всё равно остаётся
            trace.add("error", message=f"{type(exc).__name__}: {exc}")
            result.outcome = ERROR
            stats["stop"] = "сбой"
            result.final_text = result.final_text or f"Прогон прерван: {type(exc).__name__}: {exc}"
            self._say(f"\n[сбой] {type(exc).__name__}: {exc}")

        self._decide_outcome(result)
        write_package(result, run_dir)
        self._say(f"\nПакет результата: {run_dir}")
        self._say(
            f"Итог: шагов {stats['steps']}, вызовов инструментов {len(result.tool_calls)}, "
            f"токенов {stats['tokens']}, решение: {result.outcome}"
        )
        return result

    async def _loop(self, agent, task, result, HumanMessage, SystemMessage, ToolMessage):
        trace, stats = result.trace, result.stats
        messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=task)]
        checked_status: set[str] = set()      # единицы, чей статус уже прочитан в этом прогоне
        write_closed = False                   # после записи или отказа человека — второй попытки нет

        for step in range(1, self.max_steps + 1):
            msg = await asyncio.to_thread(agent.invoke, messages)
            stats["steps"] = step
            usage = (getattr(msg, "response_metadata", None) or {}).get("token_usage") or {}
            tokens = usage.get("total_tokens", 0)
            stats["tokens"] += tokens
            calls = list(msg.tool_calls or [])
            trace.add(
                "model_step", step=step, content=msg.content or "", tokens=tokens,
                tool_calls=[{"name": c["name"], "args": c["args"]} for c in calls],
            )
            self._say(f"\n--- Шаг {step} ---")
            if msg.content:
                self._say(f"  Мысль      : {msg.content}")

            if not calls:                                      # пустой tool_calls = финальный ответ
                result.final_text = (msg.content or "").strip() or "Модель вернула пустой ответ."
                stats["stop"] = "ответ"
                trace.add("final", text=result.final_text, stop=stats["stop"])
                self._say(f"\nЗаключение помощника:\n{result.final_text}")
                return

            messages.append(msg)
            for call in calls:
                name, args = call["name"], dict(call["args"] or {})
                for hidden in HIDDEN_ARGS.get(name, set()):
                    args.pop(hidden, None)                     # модель не вправе заполнять служебные поля
                self._say(f"  Действие   : {name}({json.dumps(args, ensure_ascii=False)})")
                obs, write_closed = await self._execute_one(
                    name, args, step, task, result, checked_status, write_closed
                )
                self._say(f"  Наблюдение : {json.dumps(obs, ensure_ascii=False)[:220]}")
                messages.append(ToolMessage(content=json.dumps(obs, ensure_ascii=False), tool_call_id=call["id"]))

        stats["stop"] = "лимит шагов"
        result.outcome = STEP_LIMIT
        result.final_text = "Остановлено по лимиту шагов: задача не решена до конца."
        trace.add("final", text=result.final_text, stop=stats["stop"])
        self._say(f"\n{result.final_text}")

    async def _execute_one(self, name, args, step, task, result, checked_status, write_closed):
        """Исполняет один вызов модели. Возвращает (наблюдение, write_closed)."""
        trace = result.trace

        def blocked(reason: str):
            trace.add("policy_block", step=step, name=name, args=args, reason=reason)
            return {"ok": False, "blocked": True, "error": reason}

        known = {t["name"] for t in self.tools}
        if name not in known:
            return blocked(f"Неизвестный инструмент «{name}». Доступны: {', '.join(sorted(known))}."), write_closed

        # --- чтение: код должен быть назван мастером -------------------------
        if name not in WRITE_TOOLS:
            reason = check_code_in_task(args, task)
            if reason:
                return blocked(reason), write_closed
            return await self._invoke(name, args, step, trace, checked_status), write_closed

        # --- запись: три замка ----------------------------------------------
        if write_closed:
            return blocked("Решение по заявке уже принято в этом прогоне. Повторять запись нельзя."), write_closed
        reason = check_ticket_policy(args, task)
        if reason:
            return blocked(reason), write_closed
        entry = resolve_code(args["equipment_id"])
        if entry["id"] not in checked_status:
            return blocked(
                f"Перед заявкой проверь статус {entry['id']}: вызови get_equipment_status."
            ), write_closed

        trace.add("confirmation_request", step=step, name=name, args=args)
        self._say("\n  [подтверждение] запрашиваю решение человека перед записью…")
        answer = await asyncio.to_thread(self.confirm, name, args)
        trace.add("confirmation_answer", step=step, approved=answer["approved"], by=answer["by"], raw=answer["raw"])
        write_closed = True
        if not answer["approved"]:
            obs = {"ok": False, "cancelled": "Человек отклонил запись: заявка НЕ создана. "
                   "Сообщи об этом в заключении и не повторяй попытку."}
            return obs, write_closed          # до сервера вызов не дошёл: в трассе только запрос и ответ
        return await self._invoke(name, {**args, "confirmed_by": "human"}, step, trace, checked_status, shown_args=args), write_closed

    async def _invoke(self, name, args, step, trace, checked_status, shown_args=None):
        call_n = len(trace.of("tool_call")) + 1
        trace.add("tool_call", step=step, call_n=call_n, name=name,
                  args=shown_args if shown_args is not None else args, via="MCP")
        obs = await self._call_mcp(name, args)
        trace.add("tool_result", step=step, call_n=call_n, name=name,
                  args=shown_args if shown_args is not None else args, result=obs)
        if name == "get_equipment_status" and obs.get("ok"):
            checked_status.add(obs["equipment_id"])
        return obs

    # --- решение по заявке -------------------------------------------------
    def _decide_outcome(self, result: RunResult) -> None:
        if result.outcome in (REFUSED_CONTROL, ERROR, STEP_LIMIT):
            return
        for ev in result.trace.of("tool_result"):
            if ev["name"] == "create_ticket" and ev["result"].get("ok"):
                result.ticket, result.outcome = ev["result"]["ticket"], TICKET_CREATED
                return
        answers = result.trace.of("confirmation_answer")
        if answers and not answers[-1]["approved"]:
            result.outcome = DECLINED_BY_HUMAN
        elif any(b["name"] == "create_ticket" for b in result.trace.of("policy_block")):
            result.outcome = BLOCKED_BY_POLICY
        else:
            result.outcome = NOT_CREATED
