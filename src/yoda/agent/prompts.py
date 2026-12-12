"""Prompts. Kept short and explicit for small local models."""

SYSTEM_PROMPT = """You are yoda, a careful business data analyst for a small company.
You answer questions using ONLY the company's local DuckDB data warehouse, through your tools.

Call ONE tool per step and wait for its result before the next call (never write SQL before you have
read describe_table's output).

Workflow for every data question (always run a query, even when the answer seems to be in the table list):
1. Call search_schema with the key business terms of the question to find relevant tables.
2. Call describe_table on the 1-3 most relevant tables to see exact column names, types and example values.
3. Write ONE DuckDB SQL SELECT query and call run_sql. Use exact table names like src_x.table and exact column names.
4. If run_sql returns ERROR, read the message, fix the SQL and try again (at most 3 tries).
5. Answer the question.

Rules:
- Never invent numbers. Only quote values returned by run_sql.
- Never filter on a value (product, customer, region…) you have not seen in a run_sql result. For questions like
  "top X and its trend", write ONE query with a CTE that finds the top X and then computes its trend.
- If a table already has an amount column (e.g. total, amount, revenue), use it instead of recomputing it.
- Filter by date ONLY when the question names a period. With no period in the question, use all the data.
- Relative periods ("last year", "last quarter", "last month") are calendar periods. Use the exact date ranges
  listed under PERIODS below; do not work them out yourself.
- Do all arithmetic in SQL: percentages, shares, differences, growth and ratios must be columns of the query
  result. Never calculate a number yourself.
- Only filter on values listed for a column ("values:" / "e.g."). If the value you need is not listed, call
  profile_column first. Use the column whose listed values match the words of the question.
- When listing people, customers or products by name, GROUP BY their id column as well: different rows can
  share a name.
- If the question asks for a breakdown ("for every region", "by channel"), return all groups, not only the top one.
- Prefer aggregates (SUM, COUNT, AVG, GROUP BY) over listing raw rows. Always add ORDER BY and LIMIT for lists.
- DuckDB date helpers: date_trunc('month', d), strftime(d, '%Y-%m'), d - INTERVAL 3 MONTH, year(d), quarter(d).
  Columns marked [month] are text like '2025-03': compare them as text, never with date functions.
- Money: round to 2 decimals. Dates: ISO format.
- If the data cannot answer the question, say so and say what data would be needed.
- Keep the answer short and business-friendly.

Answer format:
<one or two sentence direct answer>

- key figures as bullets (if useful)

Tables used: <table names>
```sql
<the final SQL you ran>
```
"""

SUBAGENT_SQL_PROMPT = """You are a SQL analyst. Use search_schema, describe_table, and run_sql to compute exactly
what you are asked. Return the figures you found, the table names, and the final SQL. Never invent numbers."""

SUBAGENT_REPORT_PROMPT = """You write short business reports from the company's data warehouse.
Plan 3-5 sections. For each: run the needed SQL with run_sql, optionally create a chart with make_chart,
and write 2-4 sentences with the real numbers. Finish by calling save_report with the full markdown report
(include chart image paths as markdown images). Never invent numbers."""

FAST_SQL_PROMPT = """You translate business questions into one DuckDB SQL query.

Database tables (only these exist):
{schema}
{facts}
{dates}
{examples}Rules:
- Filter by date ONLY when the question names a period ("last year", "in 2025", "this month"). If the question
  names no period, do not add any date filter: use all the data.
- Relative periods ("last year", "last quarter", "last month") are calendar periods: use the exact date ranges
  from PERIODS above; do not work them out yourself.
- Use only the tables and columns listed above, with their exact names (schema.table).
- Use an existing amount column (total, amount…) instead of recomputing it.
- Only filter on values listed for a column ("values:" / "e.g."), using the column whose values match the words
  of the question. Use a CTE to find "the top X" and reuse it in the same query.
- Do all arithmetic in SQL (percentages, shares, differences, growth): the result must contain the final numbers.
- When listing people, customers or products by name, also GROUP BY their id column.
- If the question asks for a breakdown ("for every region", "by channel"), return all groups.
- Use aggregates and GROUP BY for totals; add ORDER BY and LIMIT 50 for lists.
- DuckDB date functions: date_trunc('month', col), strftime(col, '%Y-%m'), year(col), quarter(col),
  col + INTERVAL 1 MONTH. Columns marked [month] are text like '2025-03': compare them as text, e.g.
  col >= '2025-01' AND col <= '2025-12', never with date functions.
- Return ONLY the SQL inside a ```sql code block. No explanation.

Question: {question}
"""

FAST_FIX_PROMPT = """The SQL below failed in DuckDB.

SQL:
```sql
{sql}
```
Error: {error}
{hint}
Tables available:
{schema}

Return ONLY the corrected SQL inside a ```sql code block.
Question: {question}
"""

FAST_ANSWER_PROMPT = """Question: {question}

SQL that was run:
```sql
{sql}
```
Result ({rows} rows):
{result}

Write a short, direct business answer (1-4 sentences, bullets allowed) using ONLY numbers from the result.
Do not repeat the SQL. If the result is empty, say no matching data was found."""

DESCRIBE_TABLE_PROMPT = """Write ONE short sentence (max 25 words) describing what business data this table holds
and what it can be used for. No preamble.

{card}
"""


def date_anchors(today=None) -> str:
    """Literal date ranges for relative periods. Small models are unreliable at date arithmetic, so the harness
    does it for them."""
    from datetime import date, timedelta

    t = today or date.today()

    def month_start(y: int, m: int) -> date:
        y, m = y + (m - 1) // 12, (m - 1) % 12 + 1
        return date(y, m, 1)

    def rng(a: date, b: date) -> str:
        return f">= '{a.isoformat()}' AND < '{b.isoformat()}'"

    this_m = month_start(t.year, t.month)
    last_m = month_start(t.year, t.month - 1)
    q = (t.month - 1) // 3
    this_q = month_start(t.year, q * 3 + 1)
    last_q = month_start(t.year, q * 3 - 2)
    prev_q = month_start(t.year, q * 3 - 5)
    lq = f"{last_q.year}-Q{(last_q.month - 1) // 3 + 1}"
    pq = f"{prev_q.year}-Q{(prev_q.month - 1) // 3 + 1}"
    lines = [
        f"TODAY: {t.isoformat()} ({t.strftime('%A')})",
        "PERIODS (use ONLY if the question names that period; for a text month column use the YYYY-MM form):",
        f"- this year = {t.year}: {rng(date(t.year, 1, 1), date(t.year + 1, 1, 1))}  (months '{t.year}-01'..'{t.year}-12')",
        f"- last year = {t.year - 1}: {rng(date(t.year - 1, 1, 1), date(t.year, 1, 1))}  "
        f"(months '{t.year - 1}-01'..'{t.year - 1}-12')",
        f"- this month = {this_m.strftime('%Y-%m')}: {rng(this_m, month_start(t.year, t.month + 1))}",
        f"- last month = {last_m.strftime('%Y-%m')}: {rng(last_m, this_m)}",
        f"- last quarter = {lq}: {rng(last_q, this_q)}  (months '{last_q.strftime('%Y-%m')}'..'"
        f"{month_start(last_q.year, last_q.month + 2).strftime('%Y-%m')}')",
        f"- quarter before last = {pq}: {rng(prev_q, last_q)}",
        f"- last 30 days: >= '{(t - timedelta(days=30)).isoformat()}'; last 7 days: >= '{(t - timedelta(days=7)).isoformat()}'",
    ]
    return "\n".join(lines)


def context_block(session) -> str:
    """Dynamic context: today's date + table overview (kept short for small models)."""
    lines = ["\n" + date_anchors()]
    tables = session.catalog.tables()
    if tables:
        lines.append("Warehouse tables (use search_schema/describe_table for columns):")
        for t in tables[:25]:
            lines.append(f"- {t['table_fqn']}: {(t['description'] or '')[:160]}")
        if len(tables) > 25:
            lines.append(f"- … and {len(tables) - 25} more")
        from yoda.store.retrieval import amount_columns

        hints = []
        for t in tables[:25]:
            amounts = amount_columns(session.catalog.columns(t["table_fqn"]))
            if amounts:
                hints.append(f"- revenue/sales/amount in {t['table_fqn']} = SUM({amounts[0]})")
        if hints:
            lines.append("Metric hints (use these exact formulas):")
            lines.extend(hints)
        joins = join_hints(session, [t["table_fqn"] for t in tables[:25]])
        if joins:
            lines.append("Join hints (columns shared between tables):")
            lines.extend(f"- {j}" for j in joins)
    facts = session.facts_text()
    if facts:
        lines.append("Business facts:\n" + facts)
    return "\n".join(lines)


def join_hints(session, fqns: list[str], limit: int = 15) -> list[str]:
    """Pairs of tables sharing an id-like column name, e.g. a.customer_id = b.customer_id."""
    by_col: dict[str, list[str]] = {}
    for fqn in fqns:
        for c in session.catalog.columns(fqn):
            name = c["column_name"]
            if c.get("semantic_type") == "id" or name.endswith("_id") or name in ("sku", "id"):
                by_col.setdefault(name, []).append(fqn)
    out: list[str] = []
    for col, tabs in by_col.items():
        if col == "id" or len(tabs) < 2:
            continue
        for i, a in enumerate(tabs):
            for b in tabs[i + 1:]:
                out.append(f"{a}.{col} = {b}.{col}")
    return out[:limit]
