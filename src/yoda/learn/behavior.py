"""Adapting to how the product is used: suggested questions, follow-ups and display preferences.

Everything here is derived from the feedback store. Behaviour signals only re-rank and set defaults; they never
change what counts as a correct answer (only an explicit 👍 or correction does that).
"""

from __future__ import annotations

from yoda.learn.store import FeedbackStore
from yoda.store.retrieval import amount_columns


def starter_questions(session, limit: int = 6) -> list[str]:
    """Cold-start suggestions built from the catalog, before there is any history."""
    out: list[str] = []
    for t in session.catalog.tables():
        cols = session.catalog.columns(t["table_fqn"])
        name = str(t.get("original_name") or t["table_fqn"].split(".")[-1])
        name = name.rsplit(".", 1)[0] if "." in name[-6:] else name  # 'customers.csv' -> 'customers'
        name = name.replace("_", " ").lower()
        amounts = amount_columns(cols)
        cats = [c["column_name"] for c in cols if c.get("semantic_type") == "category"]
        dates = [c for c in cols if c.get("semantic_type") in ("date", "month")]
        if amounts and cats:
            label = amounts[0].replace("_", " ")
            out.append(f"What is the total {label} by {cats[0].replace('_', ' ')} in {name}?")
            if dates:
                out.append(f"Show monthly {label} from {name} for last year")
            if len(cats) > 1:
                out.append(f"Which 5 {cats[1].replace('_', ' ')} values have the highest {label} in {name}?")
        elif cats:
            out.append(f"How many {name} are there per {cats[0].replace('_', ' ')}?")
        else:
            out.append(f"How many rows are in {name}?")
    # interleave so one big table does not take every slot
    seen, mixed = set(), []
    for q in out:
        if q not in seen:
            seen.add(q)
            mixed.append(q)
    return mixed[:limit]


def suggestions(session, store: FeedbackStore | None, limit: int = 6) -> list[dict]:
    """What to offer on the home screen: the user's own frequent and approved questions first, then verified
    examples, then catalog-based starters. Clicked suggestions rise."""
    items: list[dict] = []
    seen: set[str] = set()

    def add(text: str, kind: str, weight: float):
        key = text.casefold().strip()
        if key and key not in seen:
            seen.add(key)
            items.append({"text": text, "kind": kind, "weight": weight})

    clicks: dict[str, int] = {}
    if store is not None:
        for e in store.events("suggestion_click", 300):
            t = (e["payload"].get("text") or "").casefold().strip()
            clicks[t] = clicks.get(t, 0) + 1
        for f in store.frequent_questions(limit):
            add(f["question"], "frequent", 10 + f["count"] + (3 if f["approved"] else 0))
        for ex in store.examples("verified")[:limit]:
            add(ex["question"], "verified", 6 + min(ex.get("uses") or 0, 3))
    for i, q in enumerate(starter_questions(session, limit)):
        add(q, "starter", 3 - i * 0.1)
    for it in items:
        it["weight"] += 2 * clicks.get(it["text"].casefold().strip(), 0)
    items.sort(key=lambda it: -it["weight"])
    return [{"text": it["text"], "kind": it["kind"]} for it in items[:limit]]


def follow_ups(session, tables: list[str], sql: str | None, limit: int = 3) -> list[str]:
    """Cheap follow-up ideas from the columns of the tables the answer used."""
    if not tables or not sql:
        return []
    low = sql.lower()
    out: list[str] = []
    for fqn in tables[:2]:
        cols = session.catalog.columns(fqn)
        for c in cols:
            if c.get("semantic_type") == "category" and c["column_name"].lower() not in low:
                out.append(f"Break that down by {c['column_name'].replace('_', ' ')}")
        if any(c.get("semantic_type") in ("date", "month") for c in cols) and "month" not in low \
                and "strftime" not in low and "date_trunc" not in low:
            out.append("Show the monthly trend for that")
    if "limit" in low and "order by" in low:
        out.append("Show the bottom 5 instead")
    seen, uniq = set(), []
    for q in out:
        if q not in seen:
            seen.add(q)
            uniq.append(q)
    return uniq[:limit]


def preferences(store: FeedbackStore | None) -> dict:
    """Display defaults learned from behaviour. Explicit settings (prefs table) win over inferred ones."""
    prefs = {"auto_chart": False, "chart_kind": "bar", "show_sql": False, "learned": []}
    if store is None:
        return prefs
    answered = max(len(store.events("answer_shown", 40)), 1)
    charts = store.events("chart_open", 40)
    sql_opens = store.events("sql_open", 40)
    if len(charts) >= 3 and len(charts) / answered >= 0.5:
        prefs["auto_chart"] = True
        prefs["learned"].append("charts open automatically because you usually open them")
    kinds: dict[str, int] = {}
    for e in charts:
        k = e["payload"].get("kind")
        if k:
            kinds[k] = kinds.get(k, 0) + 1
    if kinds:
        prefs["chart_kind"] = max(kinds, key=kinds.get)
    if len(sql_opens) >= 3 and len(sql_opens) / answered >= 0.5:
        prefs["show_sql"] = True
        prefs["learned"].append("SQL is shown expanded because you usually open it")
    for key in ("auto_chart", "chart_kind", "show_sql"):
        explicit = store.get_pref(key)
        if explicit is not None:
            prefs[key] = explicit
    return prefs
