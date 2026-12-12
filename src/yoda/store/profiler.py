"""Column profiling + semantic types + heuristic table descriptions."""

from __future__ import annotations

import json
import re

import duckdb

from yoda.util import qident

MONEY = re.compile(r"price|amount|revenue|total|cost|salary|sales|value|fee|tax|discount|profit|margin|balance|"
                   r"paid|payment|spend|budget|income|expense|cogs", re.I)
QTY = re.compile(r"qty|quantity|units|count|stock|on_hand|volume", re.I)
DATEY = re.compile(r"date|time|_at$|_on$|day|month|year|period", re.I)
ID = re.compile(r"(^|_)(id|uuid|key|code|sku|number|no)$", re.I)
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", re.I)
PHONE = re.compile(r"^\+?[\d\s\-().]{7,}$")
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?")
YEAR_MONTH = re.compile(r"^(19|20)\d{2}[-/](0[1-9]|1[0-2])$")
RATE = re.compile(r"discount|rate|pct|percent|share|ratio|margin", re.I)
TOP_VALUES = 12  # category values kept per column; columns with fewer distinct values are listed in full

NUMERIC = ("INT", "DECIMAL", "DOUBLE", "FLOAT", "REAL", "NUMERIC", "HUGEINT", "BIGINT", "SMALLINT", "TINYINT")


def _between_0_and_1(lo, hi) -> bool:
    try:
        return 0 <= float(lo) and float(hi) <= 1
    except (TypeError, ValueError):
        return False


def semantic_type(name: str, dtype: str, distinct: int | None, rows: int, top: list,
                  min_value=None, max_value=None) -> str:
    d = dtype.upper()
    is_num = any(d.startswith(n) or n in d for n in NUMERIC)
    if "DATE" in d or "TIME" in d:
        return "date"
    if ID.search(name) and (distinct or 0) >= 0.9 * max(rows, 1):
        return "id"
    if is_num and RATE.search(name) and _between_0_and_1(min_value, max_value):
        return "rate"  # a fraction such as a 0.1 discount, not an amount of money
    if is_num and MONEY.search(name):
        return "money"
    if is_num and QTY.search(name):
        return "quantity"
    if ID.search(name):
        return "id"
    samples = [str(t.get("value")) for t in top if t.get("value") is not None]
    if samples and not is_num and all(YEAR_MONTH.match(s) for s in samples):
        return "month"  # text like '2025-03': must be compared as text, not with date functions
    if samples and not is_num and all(ISO_DATE.match(s) for s in samples[:3]):
        return "date"
    if samples and all(EMAIL.match(s) for s in samples[:3]):
        return "email"
    if not is_num and samples and all(PHONE.match(s) for s in samples[:3]):
        return "phone"
    if DATEY.search(name) and not is_num:
        return "date"
    if not is_num and distinct is not None and distinct <= max(50, rows * 0.05):
        return "category"
    if is_num:
        return "number"
    return "text"


def profile_table(con: duckdb.DuckDBPyConnection, schema: str, table: str, colmap: dict[str, str] | None = None):
    """Return (table_info, [column_info]) dicts."""
    colmap = colmap or {}
    fqn = f"{qident(schema)}.{qident(table)}"
    rows = con.execute(f"SELECT count(*) FROM {fqn}").fetchone()[0]
    summ = con.execute(f"SUMMARIZE {fqn}").df()
    cols = []
    for _, r in summ.iterrows():
        name = r["column_name"]
        dtype = str(r["column_type"])
        distinct = int(r["approx_unique"]) if r["approx_unique"] is not None else None
        top: list = []
        if distinct is not None and distinct <= 50 and rows:
            top_rows = con.execute(
                f"SELECT {qident(name)} AS v, count(*) AS n FROM {fqn} WHERE {qident(name)} IS NOT NULL "
                f"GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT {TOP_VALUES}"
            ).fetchall()
            top = [{"value": str(v), "count": int(n)} for v, n in top_rows]
        elif rows and not any(n in dtype.upper() for n in NUMERIC) and "DATE" not in dtype.upper():
            ex = con.execute(f"SELECT DISTINCT {qident(name)} FROM {fqn} WHERE {qident(name)} IS NOT NULL LIMIT 3"
                             ).fetchall()
            top = [{"value": str(v[0])[:60]} for v in ex]
        null_pct = float(r["null_percentage"]) if r["null_percentage"] is not None else 0.0
        cols.append({
            "column_name": name,
            "original_name": colmap.get(name, name),
            "data_type": dtype,
            "null_pct": round(null_pct, 2),
            "distinct_count": distinct,
            "min_value": None if r["min"] is None else str(r["min"])[:80],
            "max_value": None if r["max"] is None else str(r["max"])[:80],
            "top_values": top,
            "semantic_type": semantic_type(name, dtype, distinct, rows, top, r["min"], r["max"]),
        })
    sample = con.execute(f"SELECT * FROM {fqn} LIMIT 3").df()
    sample_rows = json.loads(sample.to_json(orient="records", date_format="iso", default_handler=str))
    return {"row_count": int(rows), "column_count": len(cols), "sample_rows": sample_rows}, cols


def describe_heuristic(kind: str, original: str, location: str, info: dict, cols: list[dict]) -> str:
    what = {"excel": "Excel sheet", "csv": "CSV file", "sqlite": "SQLite table", "postgres": "PostgreSQL table",
            "mysql": "MySQL table", "mongodb": "MongoDB collection", "parquet": "Parquet file", "json": "JSON file",
            "mssql": "SQL Server table", "oracle": "Oracle table"}.get(kind, "Table")
    src = location.rsplit("/", 1)[-1]
    names = ", ".join(c["column_name"] for c in cols[:12]) + (" …" if len(cols) > 12 else "")
    desc = f"{what} '{original}' from {src}: {info['row_count']:,} rows; columns {names}."
    dates = [c for c in cols if c["semantic_type"] == "date" and c["min_value"]]
    if dates:
        d = dates[0]
        desc += f" {d['column_name']} ranges {d['min_value'][:10]} → {(d['max_value'] or '')[:10]}."
    money = [c["column_name"] for c in cols if c["semantic_type"] == "money"]
    if money:
        desc += f" Money columns: {', '.join(money[:5])}."
    return desc
