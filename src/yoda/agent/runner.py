"""Run a question through the deep agent (streaming events) or the fast path, with automatic fallback."""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, ToolMessage

from yoda.agent import fastpath
from yoda.agent.builder import build_agent
from yoda.agent.session import Session

EventFn = Callable[[str, dict], None]  # kind: tool_call | tool_result | todo | answer | info | error


@dataclass
class RunResult:
    text: str
    sql: list[str] = field(default_factory=list)
    mode: str = "deep"
    tool_calls: int = 0
    interaction_id: int | None = None  # id in the feedback store, for 👍/👎
    final_sql: str | None = None       # the last query that ran successfully
    tables: list[str] = field(default_factory=list)
    seconds: float = 0.0
    examples_used: int = 0


def _text(content) -> str:
    if isinstance(content, list):
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).strip()


class Runner:
    def __init__(self, session: Session, model, mode: str = "deep", gateway=None):
        self.session = session
        self.model = model
        self.mode = mode
        self.gateway = gateway or getattr(model, "gateway", None)
        self._agent = None
        self.thread_id = str(uuid.uuid4())
        self.use_examples = True  # add verified examples from the feedback store to prompts
        self.record = True        # log interactions to the feedback store
        self.source = "cli"       # cli | repl | web: where questions come from
        self.model_label = ""
        self._last: tuple[str, str] | None = None  # previous question and its SQL, for follow-ups in the fast path

    @property
    def agent(self):
        if self._agent is None:
            self._agent = build_agent(self.session, self.model)
        return self._agent

    def new_thread(self) -> None:
        self.thread_id = str(uuid.uuid4())
        self._last = None

    def ask(self, question: str, on_event: EventFn | None = None, mode: str | None = None) -> RunResult:
        emit = on_event or (lambda _k, _d: None)
        mode = mode or self.mode
        verdict = self._screen(question, mode)
        if verdict is not None:
            if verdict.blocked:
                emit("info", {"text": f"stopped by guardrail: {', '.join(verdict.rules)}"})
                emit("answer", {"text": verdict.message})
                return RunResult(verdict.message, [], "blocked", 0)
            if verdict.text != question:
                emit("info", {"text": "sensitive text in the question was redacted before it reached the model"})
                question = verdict.text
        t0 = time.time()
        first_query = len(self.session.queries)
        block, hits = self._examples(question)
        if hits:
            emit("info", {"text": f"using {len(hits)} verified example(s) from your feedback"})
        res = None
        if mode == "auto":
            # Evals show the fixed NL→SQL loop is more accurate than the tool-calling agent on small models,
            # so try it first and keep the agent for what the loop cannot answer.
            res = self._fast(question, emit, block, final=False)
            if res is None:
                emit("info", {"text": "the quick path found no working query; trying the deep agent"})
        if res is not None:
            pass
        elif mode == "fast":
            res = self._fast(question, emit, block)
        else:
            try:
                res = self._deep(question, emit, block)
            except Exception as e:  # noqa: BLE001 - small models sometimes emit malformed tool calls
                emit("info", {"text": f"deep agent failed ({type(e).__name__}: {str(e)[:160]}); using fast path"})
                res = self._fast(question, emit, block)
        return self._finish(question, res, t0, first_query, hits)

    # -- learning ---------------------------------------------------------------------------------------
    def _examples(self, question: str):
        """Verified question → SQL pairs from the user's feedback that resemble this question."""
        store = self.session.feedback
        cfg = self.session.settings.learn
        if store is None or not self.use_examples or cfg.examples <= 0:
            return "", []
        from yoda.learn.examples import ExampleBank

        known = {t["table_fqn"] for t in self.session.catalog.tables()}
        # Loosely related examples mislead a small model (measured: the test split fell from 25/27 to 21/27 with
        # a 0.25 threshold), so only close matches are used, and closer still for follow-up questions.
        threshold = cfg.followup_similarity if self._last else cfg.min_similarity
        return ExampleBank(store, known).prompt_block(question, cfg.examples, threshold)

    def _finish(self, question: str, res: RunResult, t0: float, first_query: int, hits: list) -> RunResult:
        ran = self.session.queries[first_query:]
        res.seconds = round(time.time() - t0, 2)
        res.examples_used = len(hits)
        if ran:
            res.final_sql = ran[-1].sql
            res.tables = self.session.tables_in(res.final_sql)
            self._last = (question, res.final_sql)
        store = self.session.feedback
        if store is None or not self.record:
            return res
        from yoda.learn.examples import similarity

        prev = store.last_interaction()
        if prev and prev.get("rating") is None and prev["question"].casefold() != question.casefold():
            try:
                from datetime import datetime

                age = (datetime.now() - datetime.fromisoformat(prev["ts"])).total_seconds()
            except ValueError:
                age = 1e9
            if age < 120 and similarity(prev["question"], question) >= 0.5:
                store.log_event("rephrase", prev["id"])  # asking again right away suggests the answer missed
        res.interaction_id = store.log_interaction(
            question, res.text, res.final_sql, res.tables, res.mode, self.model_label, res.seconds,
            ok=bool(res.final_sql) and "could not build a working query" not in res.text, source=self.source)
        if hits:
            store.mark_used([h.id for h in hits])
        self.session.refresh_usage()
        return res

    def _screen(self, question: str, mode: str):
        """Guardrail checks on the question: patterns first, then (deep mode) the model's own classification."""
        gw = self.gateway
        if gw is None or not gw.enabled:
            return None
        v = gw.check_input(question)
        if v.blocked:
            return v
        check = gw.cfg.intent_check
        if check == "on" or (check == "auto" and mode in ("deep", "auto")):
            c = gw.classify(v.text, getattr(self.model, "inner", self.model))
            if c.blocked:
                return c
        return v

    def _fast(self, question: str, emit: EventFn, examples: str = "", final: bool = True) -> RunResult | None:
        """The fixed NL→SQL→answer loop. With `final=False` a failure returns None so the caller can try the
        deep agent instead of showing "could not build a query"."""
        def ev(kind: str, text: str):
            if kind == "sql":
                emit("tool_call", {"name": "run_sql", "args": {"sql": text}})
            elif kind == "result":
                emit("tool_result", {"name": "run_sql", "content": text})
            elif kind == "error":
                emit("tool_result", {"name": "run_sql", "content": f"ERROR: {text}"})
            elif kind == "tables":
                emit("tool_call", {"name": "search_schema", "args": {"tables": text}})

        previous = ""
        store = self.session.feedback
        if self._last and store is not None:
            # never carry a query the user marked wrong into the next prompt; carry their correction instead
            prev = store.last_interaction()
            if prev and prev["question"] == self._last[0] and prev.get("rating") == -1:
                self._last = (self._last[0], prev["corrected_sql"]) if prev.get("corrected_sql") else None
        if self._last:
            previous = (f"Previous question: {self._last[0]}\nPrevious SQL:\n```sql\n{self._last[1]}\n```\n"
                        "If the new question is a follow-up (\"break that down by…\", \"same for last year\", "
                        "\"only the top 3\"), change the previous SQL accordingly. If it is a new question, "
                        "ignore the previous SQL.\n")
        ans = fastpath.answer(self.session, self.model, question, on_event=ev, examples=examples,
                              previous=previous)
        if not final and ans.df is None:
            return None
        text = ans.text
        if ans.sql and ans.df is not None:
            text += f"\n\nTables used: {', '.join(ans.tables)}\n```sql\n{ans.sql}\n```"
        emit("answer", {"text": text})
        return RunResult(text, [ans.sql] if ans.sql else [], "fast", ans.attempts)

    def _deep(self, question: str, emit: EventFn, examples: str = "") -> RunResult:
        config = {"configurable": {"thread_id": self.thread_id}, "recursion_limit": 60}
        final = ""
        sqls: list[str] = []
        calls = 0
        sql_calls = sql_ok = 0
        seen_ids: set[str] = set()
        content = f"{question}\n\n{examples}" if examples else question
        for ns, update in self.agent.stream({"messages": [{"role": "user", "content": content}]}, config,
                                            stream_mode="updates", subgraphs=True):
            sub = bool(ns)
            if not isinstance(update, dict):
                continue
            for node, payload in update.items():
                if not isinstance(payload, dict):
                    continue
                if "todos" in payload and payload["todos"]:
                    emit("todo", {"todos": payload["todos"]})
                msgs = payload.get("messages") or []
                if not isinstance(msgs, list):
                    msgs = getattr(msgs, "value", None) or []
                for m in msgs:
                    mid = getattr(m, "id", None)
                    if mid and mid in seen_ids:
                        continue
                    if mid:
                        seen_ids.add(mid)
                    if isinstance(m, AIMessage):
                        for tc in m.tool_calls or []:
                            calls += 1
                            if tc["name"] == "run_sql" and "sql" in tc["args"]:
                                sqls.append(tc["args"]["sql"])
                            emit("tool_call", {"name": tc["name"], "args": tc["args"], "sub": sub})
                        if not m.tool_calls and not sub:
                            t = _text(m.content)
                            if t:
                                final = t
                    elif isinstance(m, ToolMessage):
                        content = _text(m.content)
                        if m.name == "run_sql":
                            sql_calls += 1
                            sql_ok += not content.startswith("ERROR")
                        emit("tool_result", {"name": m.name, "content": content, "sub": sub})
        if not final:
            raise RuntimeError("agent finished without an answer")
        if sql_calls and not sql_ok:
            # Never present an answer that no successful query backs up.
            emit("info", {"text": "no SQL query succeeded in deep mode; retrying with the fast path"})
            return self._fast(question, emit, examples)
        emit("answer", {"text": final})
        return RunResult(final, sqls, "deep", calls)
