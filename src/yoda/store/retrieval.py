"""BM25 schema retrieval so small models only see relevant tables."""

from __future__ import annotations

import math
import re

from rank_bm25 import BM25Okapi

from yoda.store.catalog import Catalog

TOKEN = re.compile(r"[a-z0-9]+")
CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")

SYNONYMS = {
    "revenue": ["sales", "amount", "total", "price", "income"],
    "sales": ["revenue", "orders", "amount", "invoice"],
    "customer": ["client", "buyer", "account"],
    "client": ["customer"],
    "product": ["item", "sku", "article"],
    "item": ["product", "sku"],
    "stock": ["inventory", "on_hand", "quantity"],
    "inventory": ["stock", "on_hand"],
    "expense": ["cost", "spend", "expenses"],
    "cost": ["expense", "cogs", "price"],
    "employee": ["staff", "worker", "salary"],
    "profit": ["margin", "revenue", "cost"],
    "margin": ["profit", "revenue", "cost"],
    "supplier": ["vendor"],
    "vendor": ["supplier"],
    "order": ["sales", "invoice", "purchase"],
}


def tokenize(text: str) -> list[str]:
    text = CAMEL.sub(" ", str(text)).lower().replace("_", " ")
    toks = TOKEN.findall(text)
    out = []
    for t in toks:
        out.append(t)
        if len(t) > 3 and t.endswith("s"):
            out.append(t[:-1])
    return out


class SchemaIndex:
    def __init__(self, catalog: Catalog):
        self.catalog = catalog
        self.docs: list[str] = []
        self.cards: dict[str, str] = {}
        self.usage: dict[str, float] = {}  # table -> usefulness score learned from feedback and behaviour
        self.usage_boost: float = 0.15
        self._bm25: BM25Okapi | None = None
        self.rebuild()

    def rebuild(self) -> None:
        self.docs, corpus = [], []
        for t in self.catalog.tables():
            fqn = t["table_fqn"]
            cols = self.catalog.columns(fqn)
            parts = [fqn, t.get("original_name") or "", t.get("description") or "", t.get("source_name") or ""]
            for c in cols:
                parts += [c["column_name"], c.get("original_name") or "", c.get("semantic_type") or ""]
                if c.get("semantic_type") == "category":
                    parts += [str(v.get("value")) for v in c["top_values"]]
            self.docs.append(fqn)
            corpus.append(tokenize(" ".join(parts)))
            self.cards[fqn] = compact_card(t, cols)
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, k: int = 5) -> list[str]:
        if not self._bm25:
            return []
        q = tokenize(query)
        q += [s for t in q for s in SYNONYMS.get(t, [])]
        scores = list(self._bm25.get_scores(q))
        if self.usage and self.usage_boost:
            top = math.log1p(max(self.usage.values()))
            for i, doc in enumerate(self.docs):  # a nudge between close matches, never enough to beat relevance
                if scores[i] > 0 and doc in self.usage:
                    scores[i] *= 1 + self.usage_boost * math.log1p(self.usage[doc]) / top
        ranked = sorted(zip(scores, self.docs), key=lambda x: -x[0])
        top = [d for s, d in ranked[:k] if s > 0]
        return top or [d for _, d in ranked[: min(k, 3)]]


AMOUNT_NAME = re.compile(r"^(total|amount|revenue|sales|net|gross|subtotal|line_total|net_amount|total_amount|"
                         r"grand_total|value)(_|$)", re.I)


def amount_columns(cols: list[dict]) -> list[str]:
    return [c["column_name"] for c in cols if c.get("semantic_type") == "money" and AMOUNT_NAME.search(c["column_name"])]


def column_note(c: dict, max_values: int = 12) -> str:
    """What the model needs to know to filter on this column correctly."""
    kind = c.get("semantic_type")
    top = c.get("top_values") or []
    if kind == "category" and top:
        vals = ", ".join(repr(v["value"]) for v in top[:max_values])
        complete = (c.get("distinct_count") or 0) <= len(top) and len(top) <= max_values
        return f" values: {vals}" if complete else f" e.g. {vals}"
    if kind == "month" and c.get("min_value") is not None:
        lo, hi = str(c["min_value"]), str(c["max_value"])
        return (f" text 'YYYY-MM' from {lo} to {hi}; compare as text, e.g. {c['column_name']} >= '{hi[:4]}-01' AND "
                f"{c['column_name']} <= '{hi[:4]}-12' (no date functions, no full dates)")
    if kind == "rate":
        return f" fraction between {c.get('min_value')} and {c.get('max_value')} (0.1 = 10%), not money"
    if kind in ("date", "money", "quantity", "number") and c.get("min_value") is not None:
        return f" range {str(c['min_value'])[:19]} .. {str(c['max_value'])[:19]}"
    return ""


def compact_card(t: dict, cols: list[dict]) -> str:
    """CREATE-TABLE-like compact schema description."""
    lines = [f"TABLE {t['table_fqn']}  -- {t.get('row_count') or 0:,} rows; {t.get('description') or ''}"[:400]]
    amounts = amount_columns(cols)
    if amounts:
        lines.append(f"  -- final amount column(s): {', '.join(amounts)} (already includes quantity/discounts; "
                     f"SUM these for revenue/sales, do not recompute)")
    for c in cols:
        lines.append(f"  {c['column_name']} {c['data_type']} [{c.get('semantic_type')}]{column_note(c)}")
    return "\n".join(lines)
