"""LangChain tools bound to a Session. All SQL goes through the read-only guard."""

from __future__ import annotations

import difflib
import re

import duckdb
from langchain_core.tools import StructuredTool

from yoda.agent.format import df_to_markdown
from yoda.agent.guard import GuardError
from yoda.agent.session import Session
from yoda.audit import audit
from yoda.reports.charts import chart_path, save_png
from yoda.util import qident, slugify


def _err_hint(session: Session, err: str, sql: str = "") -> str:
    """Hints for a failed query: DuckDB equivalents of functions from other dialects, close names for
    'not found' errors, and the real columns of the referenced tables."""
    from yoda.agent.hints import dialect_hint

    hints: list[str] = []
    dh = dialect_hint(err)
    if dh:
        hints.append(dh)
    if "not found" not in err and "does not exist" not in err:
        return ("\n" + "\n".join(hints)) if hints else ""
    m = re.search(r'(?:column|Column|Table|table)[^"]*"([\w.]+)"', err)
    referenced: list[str] = []
    try:
        import sqlglot
        from sqlglot import exp

        tree = sqlglot.parse_one(sql, read="duckdb")
        ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
        for t in tree.find_all(exp.Table):
            name = ".".join(p for p in (t.db, t.name) if p)
            if t.name not in ctes:
                fqn = session.catalog.resolve_table(name)
                if fqn and fqn not in referenced:
                    referenced.append(fqn)
    except Exception:  # noqa: BLE001 - hints are best-effort
        pass
    names: set[str] = set()
    for t in session.catalog.tables():
        names.add(t["table_fqn"])
        names.update(c["column_name"] for c in session.catalog.columns(t["table_fqn"]))
    if m:
        missing = m.group(1).split(".")[-1]
        close = difflib.get_close_matches(missing, list(names), n=5, cutoff=0.5)
        if close:
            hints.append(f"Did you mean: {', '.join(close)}")
    for fqn in referenced[:3]:
        cols = ", ".join(f"{c['column_name']}[{c['semantic_type']}]" for c in session.catalog.columns(fqn))
        hints.append(f"Columns of {fqn}: {cols}")
    return ("\n" + "\n".join(hints)) if hints else ""


def build_tools(session: Session) -> list[StructuredTool]:
    cfg = session.settings.agent

    def list_tables(source: str = "") -> str:
        """List all tables in the data warehouse with row counts and descriptions.
        Optionally filter by source name."""
        rows = session.catalog.tables()
        if source:
            rows = [r for r in rows if source.lower() in (r.get("source_name") or "").lower()]
        if not rows:
            return "No tables yet. The user must run `yoda scan` and `yoda ingest` first."
        out = [f"{r['table_fqn']} · {r['row_count']:,} rows · {(r['description'] or '')[:140]}" for r in rows[:60]]
        if len(rows) > 60:
            out.append(f"… {len(rows) - 60} more; use search_schema")
        return "\n".join(out)

    def search_schema(query: str, k: int = 5) -> str:
        """Find the tables most relevant to a business question. Pass key terms like
        'revenue by product month' or 'customer region'. Returns tables with their columns."""
        hits = session.index.search(query, k=max(1, min(int(k), 10)))
        if not hits:
            return "No tables found. The warehouse is empty."
        return "\n\n".join(session.index.cards[h] for h in hits)

    def describe_table(table: str) -> str:
        """Show the columns (name, type, null %, distinct count, min/max, example values) and 3 sample rows of
        a table. Use the exact table name, e.g. src_sales_xlsx.sales_orders."""
        fqn = session.catalog.resolve_table(table)
        if fqn is None:
            names = [t["table_fqn"] for t in session.catalog.tables()]
            close = difflib.get_close_matches(table, names, n=5, cutoff=0.3)
            return f"ERROR: table {table!r} not found. Similar: {', '.join(close) or 'none'}"
        t = session.catalog.table(fqn)
        cols = session.catalog.columns(fqn)
        lines = [f"TABLE {fqn} ({t['row_count']:,} rows) original name: {t['original_name']}",
                 f"Description: {t['description']}", "Columns:"]
        from yoda.store.retrieval import column_note

        for c in cols:
            lines.append(f"- {c['column_name']} {c['data_type']} [{c['semantic_type']}] nulls {c['null_pct']}% "
                         f"distinct≈{c['distinct_count']}{column_note(c)}")
        import json

        sample = t["sample_rows"]
        if isinstance(sample, str):
            sample = json.loads(sample)
        from yoda.store.retrieval import amount_columns

        amounts = amount_columns(cols)
        if amounts:
            lines.append(f"NOTE: final amount column(s): {', '.join(amounts)}. They already include quantity and "
                         f"discounts: SUM them for revenue/sales instead of recomputing from price × quantity.")
        lines.append("Sample rows: " + json.dumps(sample, default=str)[:1200])
        return "\n".join(lines)

    def run_sql(sql: str, max_rows: int = 40) -> str:
        """Run ONE read-only DuckDB SQL SELECT query on the warehouse and return the result as a table.
        Use exact schema.table names. Returns 'ERROR: ...' with hints if the query fails."""
        try:
            res = session.query(sql)
        except GuardError as e:
            return f"ERROR (blocked): {e}. Only SELECT queries on warehouse tables are allowed."
        except duckdb.Error as e:
            msg = str(e).split("\n")[0][:500]
            return f"ERROR: {msg}{_err_hint(session, msg, sql)}"
        n = max(1, min(int(max_rows), cfg.max_rows_in_context))
        return f"{res.total_rows:,} rows\n" + df_to_markdown(res.df, n, cfg.max_chars_in_context)

    def profile_column(table: str, column: str) -> str:
        """Distribution of one column: for numbers min/avg/quantiles, for text the top 15 values with counts."""
        fqn = session.catalog.resolve_table(table)
        if fqn is None:
            return f"ERROR: table {table!r} not found"
        schema, tbl = fqn.split(".", 1)
        ref = f"{qident(schema)}.{qident(tbl)}"
        col = qident(column)
        try:
            cur = session.wh.cursor()
            try:
                dtype = cur.execute(f"SELECT typeof({col}) FROM {ref} LIMIT 1").fetchone()
            finally:
                cur.close()
            if dtype and any(k in dtype[0].upper() for k in ("INT", "DOUBLE", "DECIMAL", "FLOAT")):
                sql = (f"SELECT min({col}) AS min, quantile_cont({col}, 0.25) AS p25, median({col}) AS median, "
                       f"avg({col}) AS avg, quantile_cont({col}, 0.75) AS p75, max({col}) AS max, "
                       f"count(*) - count({col}) AS nulls FROM {ref}")
            else:
                sql = f"SELECT {col} AS value, count(*) AS n FROM {ref} GROUP BY 1 ORDER BY 2 DESC LIMIT 15"
            return df_to_markdown(session.query(sql).df, 20)
        except (duckdb.Error, GuardError) as e:
            return f"ERROR: {str(e).splitlines()[0]}"

    def make_chart(sql: str, kind: str = "bar", x: str = "", y: str = "", title: str = "") -> str:
        """Run a SELECT and save a chart PNG. kind: bar|line|pie|scatter. x = category/date column,
        y = numeric column (comma-separated for several). Returns the saved image path."""
        try:
            res = session.query(sql)
        except (GuardError, duckdb.Error) as e:
            return f"ERROR: {str(e).splitlines()[0]}"
        if res.df.empty:
            return "ERROR: query returned no rows"
        ys = [c.strip() for c in y.split(",") if c.strip()] or None
        try:
            path = save_png(res.df, chart_path(session.ws.reports_dir, title), kind if kind in (
                "bar", "line", "pie", "scatter") else "bar", x or None, ys, title)
        except Exception as e:  # noqa: BLE001
            return f"ERROR: could not draw chart: {e}"
        session.last_chart = path
        return f"Chart saved: {path}"

    def save_report(title: str, markdown: str) -> str:
        """Save a markdown report (title + full markdown body) to the workspace reports folder."""
        session.ws.reports_dir.mkdir(parents=True, exist_ok=True)
        path = session.ws.reports_dir / f"{slugify(title, 60)}.md"
        body = markdown if markdown.lstrip().startswith("#") else f"# {title}\n\n{markdown}"
        path.write_text(body)
        audit(session.ws.audit_path, "report", path=str(path))
        return f"Report saved: {path}"

    def remember_fact(fact: str) -> str:
        """Remember a business fact or definition for future questions
        (e.g. 'fiscal year starts in April', 'GM means revenue minus unit_cost*quantity')."""
        fact = fact.strip()
        if not fact:
            return "ERROR: empty fact"
        session.catalog.add_fact(fact)
        mem = session.ws.memories_dir / "AGENTS.md"
        session.ws.ensure()
        with mem.open("a") as f:
            f.write(f"- {fact}\n")
        return f"Remembered: {fact}"

    fns = [list_tables, search_schema, describe_table, run_sql, profile_column, make_chart, save_report,
           remember_fact]
    return [StructuredTool.from_function(f) for f in fns]


ANALYST_TOOLS = {"search_schema", "describe_table", "run_sql", "profile_column", "list_tables"}
