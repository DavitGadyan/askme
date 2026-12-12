"""Read-only SQL guard: AST allow-list + function deny-list (sqlglot, DuckDB dialect)."""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp


class GuardError(ValueError):
    pass


ALLOWED_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Describe, exp.Show, exp.Summarize)
WRITE_NODES = tuple(
    getattr(exp, n) for n in (
        "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "Copy", "Attach", "Detach", "Set",
        "Command", "Install", "Load", "Export", "Import", "Use", "Pragma", "Transaction", "Commit", "Rollback",
        "TruncateTable", "Grant", "Revoke", "Analyze",
    ) if hasattr(exp, n)
)
DENY_FUNCS = re.compile(
    r"^(read_\w+|\w+_scan|glob|getenv|query|query_table|system|shell|sqlite_attach|\w+_query|\w+_execute|"
    r"http\w*|load_extension|install_extension|current_setting|duckdb_secrets|write_\w+|pragma_\w+)$",
    re.I,
)
FILE_LIKE = re.compile(r"[/\\]|\.(csv|tsv|parquet|json|jsonl|xlsx?|db|sqlite3?|duckdb|txt)$|^(s3|https?|gcs|az)://",
                       re.I)


def _func_name(f: exp.Func) -> str:
    if isinstance(f, exp.Anonymous):
        return str(f.this)
    return f.sql_name() if hasattr(f, "sql_name") else type(f).__name__


def check(sql: str) -> exp.Expression:
    """Validate a single read-only statement. Returns the parsed tree or raises GuardError."""
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise GuardError("empty query")
    try:
        trees = [t for t in sqlglot.parse(sql, read="duckdb") if t is not None]
    except sqlglot.errors.ParseError as e:
        raise GuardError(f"could not parse SQL: {str(e).splitlines()[0]}") from e
    if len(trees) != 1:
        raise GuardError("only one statement is allowed")
    tree = trees[0]
    if not isinstance(tree, ALLOWED_ROOTS):
        raise GuardError(f"only read-only SELECT queries are allowed (got {type(tree).__name__.upper()})")
    for node in tree.walk():
        if isinstance(node, WRITE_NODES):
            raise GuardError(f"write/DDL operation {type(node).__name__.upper()} is not allowed")
        if isinstance(node, exp.Func):
            name = _func_name(node)
            if DENY_FUNCS.match(name):
                raise GuardError(f"function {name}() is not allowed (no file/network/system access)")
        if isinstance(node, exp.Table):
            ident = node.this
            name = ident.name if isinstance(ident, exp.Identifier) else (ident.sql() if ident is not None else "")
            if isinstance(ident, exp.Literal) or FILE_LIKE.search(name or ""):
                raise GuardError(f"reading files directly ({name}) is not allowed; query warehouse tables")
            if isinstance(ident, exp.Func) and DENY_FUNCS.match(_func_name(ident)):
                raise GuardError(f"table function {_func_name(ident)}() is not allowed")
    return tree


def ensure_limit(sql: str, limit: int = 10_000) -> str:
    """Wrap SELECTs without an outer LIMIT."""
    tree = check(sql)
    if isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)) and not tree.args.get("limit"):
        return f"SELECT * FROM ({sql.strip().rstrip(';')}) AS _q LIMIT {limit}"
    return sql.strip().rstrip(";")
