"""Fast path: a fixed NL -> SQL -> answer loop for small models (< 3B) or when tool calling fails."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

import duckdb
import pandas as pd
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

from yoda.agent.format import df_to_markdown
from yoda.agent.guard import GuardError
from yoda.agent.prompts import FAST_ANSWER_PROMPT, FAST_FIX_PROMPT, FAST_SQL_PROMPT
from yoda.agent.session import Session

SQL_BLOCK = re.compile(r"```(?:sql|duckdb)?\s*(.+?)```", re.S | re.I)
THINK = re.compile(r"<think>.*?</think>", re.S)


def extract_sql(text: str) -> str:
    text = THINK.sub("", text)
    m = SQL_BLOCK.search(text)
    if m:
        return m.group(1).strip().rstrip(";")
    m = re.search(r"\b(WITH|SELECT)\b.+", text, re.S | re.I)
    if m:
        return m.group(0).strip().split("\n\n")[0].rstrip(";")
    return text.strip()


@dataclass
class Answer:
    text: str
    sql: str | None = None
    df: pd.DataFrame | None = None
    tables: list[str] = field(default_factory=list)
    attempts: int = 0
    error: str | None = None


def _content(msg) -> str:
    c = msg.content
    if isinstance(c, list):
        c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return THINK.sub("", c).strip()


def answer(session: Session, model: BaseChatModel, question: str, *, k: int = 4,
           on_event: Callable[[str, str], None] | None = None, examples: str = "", previous: str = "") -> Answer:
    """`examples` is an optional block of verified question → SQL pairs from the feedback store; `previous`
    describes the last turn so follow-up questions work."""
    emit = on_event or (lambda _kind, _text: None)
    hits = session.index.search(question, k=k)
    if previous:  # a follow-up rarely names its tables: keep the ones the previous query used
        for fqn in session.tables_in(previous.split("```sql", 1)[-1].split("```", 1)[0]):
            if fqn not in hits:
                hits.append(fqn)
    if not hits:
        return Answer("The warehouse is empty. Run `yoda scan` and `yoda ingest` first.")
    gw = getattr(model, "gateway", None)
    clean = gw.sanitize_data if gw is not None else (lambda t: t)
    schema = clean("\n\n".join(session.index.cards[h] for h in hits))
    from yoda.agent.prompts import join_hints

    facts = session.facts_text()
    facts_block = f"\nBusiness facts:\n{facts}\n" if facts else ""
    joins = join_hints(session, hits)
    if joins:
        facts_block += "\nJoin keys:\n" + "\n".join(f"- {j}" for j in joins) + "\n"
    emit("tables", ", ".join(hits))

    from yoda.agent.hints import dialect_hint
    from yoda.agent.prompts import date_anchors

    prompt = FAST_SQL_PROMPT.format(schema=schema, facts=facts_block, question=question, dates=date_anchors(),
                                    examples=examples + previous)
    sql = extract_sql(_content(model.invoke([HumanMessage(prompt)])))
    retries = session.settings.agent.sql_retries
    err = None
    res = None
    attempt = 0
    for attempt in range(1, retries + 2):
        emit("sql", sql)
        try:
            res = session.query(sql)
            err = None
            break
        except (GuardError, duckdb.Error) as e:
            err = str(e).splitlines()[0][:400]
            emit("error", err)
            if attempt > retries:
                break
            fix = FAST_FIX_PROMPT.format(sql=sql, error=err, hint=dialect_hint(err), schema=schema,
                                         question=question)
            sql = extract_sql(_content(model.invoke([HumanMessage(fix)])))
    if res is None:
        return Answer(f"I could not build a working query for that question. Last error: {err}", sql=sql,
                      tables=hits, attempts=attempt, error=err)
    emit("result", df_to_markdown(res.df, 10, 2000))
    text = _content(model.invoke([HumanMessage(FAST_ANSWER_PROMPT.format(
        question=question, sql=sql, rows=res.total_rows, result=clean(df_to_markdown(res.df, 30, 3500))))]))
    used = [h for h in hits if h.split(".")[-1] in sql or h in sql]
    return Answer(text, sql=sql, df=res.df, tables=used or hits, attempts=attempt)
