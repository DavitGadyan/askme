"""Turn feedback into training data: supervised pairs (question → SQL) and preference pairs for DPO.

The files hold the prompt the fast path would build (schema cards, date ranges, the question) and SQL. They never
contain rows from the user's data, and they never leave the machine.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from yoda.agent.prompts import FAST_SQL_PROMPT, date_anchors, join_hints


def build_prompt(session, question: str, when: date | None = None, k: int = 4) -> str:
    """The same prompt the fast path sends, without learned examples (the adapter should not depend on them)."""
    hits = session.index.search(question, k=k)
    schema = "\n\n".join(session.index.cards[h] for h in hits)
    facts = session.facts_text()
    block = f"\nBusiness facts:\n{facts}\n" if facts else ""
    joins = join_hints(session, hits)
    if joins:
        block += "\nJoin keys:\n" + "\n".join(f"- {j}" for j in joins) + "\n"
    return FAST_SQL_PROMPT.format(schema=schema, facts=block, question=question, dates=date_anchors(when), examples="")


def _fence(sql: str) -> str:
    return f"```sql\n{sql.strip().rstrip(';')}\n```"


def _when(ts: str | None) -> date | None:
    try:
        return date.fromisoformat((ts or "")[:10])
    except ValueError:
        return None


def build(session) -> tuple[list[dict], list[dict]]:
    """Returns (sft_rows, dpo_rows) from verified examples and preference pairs."""
    store = session.feedback
    if store is None:
        return [], []
    sft: dict[tuple[str, str], dict] = {}
    dpo: list[dict] = []
    for ex in store.examples("verified"):
        prompt = build_prompt(session, ex["question"], _when(ex.get("ts")))
        sft[(ex["question"], ex["sql"])] = {
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": _fence(ex["sql"])}],
            "source": ex.get("source")}
    for p in store.pairs():
        prompt = build_prompt(session, p["question"], _when(p.get("ts")))
        sft.setdefault((p["question"], p["chosen"]), {
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": _fence(p["chosen"])}],
            "source": p.get("source")})
        if p.get("rejected"):
            dpo.append({"prompt": [{"role": "user", "content": prompt}], "chosen": _fence(p["chosen"]),
                        "rejected": _fence(p["rejected"]), "source": p.get("source")})
    return list(sft.values()), dpo


def export(session, out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir or session.ws.datasets_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft, dpo = build(session)
    paths = {"sft": out_dir / "sft.jsonl", "dpo": out_dir / "dpo.jsonl"}
    for name, rows in (("sft", sft), ("dpo", dpo)):
        with paths[name].open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"sft": len(sft), "dpo": len(dpo), "dir": str(out_dir), "paths": {k: str(v) for k, v in paths.items()}}


def collect_from_eval(session, run, *, teach: bool = False) -> int:
    """Use dev-split eval results the way a user would give feedback.

    Every dev case adds a supervised pair (question → gold SQL); a failed case with SQL also adds a preference
    pair (gold chosen, the model's SQL rejected). With `teach`, the gold SQL also goes into the example bank,
    as if the user had corrected the answer. The test split is never touched, so it stays a fair measure.
    """
    store = session.feedback
    if store is None:
        return 0
    n = 0
    for r in run.results:
        if r.split != "dev" or r.error.startswith("gold SQL failed"):
            continue
        rejected = r.pred_sql if (not r.sql_ok and r.pred_sql) else None
        store.add_pair(r.question, r.gold_sql, rejected, "eval")
        if teach:
            store.add_example(r.question, r.gold_sql, session.tables_in(r.gold_sql), "verified",
                              "eval-correction" if not r.passed else "eval-approved")
        n += 1
    session.refresh_usage()
    return n
