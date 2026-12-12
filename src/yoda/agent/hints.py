"""Hints that turn a DuckDB error into the fix. Small models often write MySQL/SQL Server/Postgres functions."""

from __future__ import annotations

import re

_FUNCTIONS = [
    (r"timestampadd|dateadd|date_add|date_sub|adddate|subdate|add_months",
     "DuckDB has no such function. Add or subtract intervals: col + INTERVAL 1 MONTH, col - INTERVAL 7 DAY."),
    (r"datediff|timestampdiff|months_between", "Use date_diff('day', start, end) (or 'month', 'year')."),
    (r"date_format|to_char|format_date|formatdatetime", "Use strftime(col, '%Y-%m') to format a date."),
    (r"getdate|sysdate|curdate|now", "Use current_date (a DATE) or current_timestamp."),
    (r"isnull|ifnull|nvl", "Use coalesce(a, b)."),
    (r"to_date|str_to_date|parse_date", "Use CAST(col AS DATE) or strptime(col, '%Y-%m-%d')."),
    (r"year_month|yearmonth|eomonth", "Use strftime(col, '%Y-%m') or date_trunc('month', col)."),
    (r"len", "Use length(col)."),
    (r"charindex|instr|locate", "Use strpos(text, part) or contains(text, part)."),
    (r"top", "DuckDB uses LIMIT n at the end of the query, not TOP n."),
    (r"group_concat|listagg", "Use string_agg(col, ', ')."),
]
_MISSING_FUNC = re.compile(r"(?:Scalar |Table |Aggregate )?Function with name \"?([\w.]+)\"? does not exist", re.I)

_PATTERNS = [
    (r"WHERE clause cannot contain aggregates",
     "Aggregates are not allowed in WHERE. Compute them in a CTE (WITH x AS (...)) and filter on that, or use HAVING."),
    (r"must appear in the GROUP BY clause",
     "Every selected column must be in GROUP BY or inside an aggregate such as SUM() or MAX()."),
    (r"Cannot compare values of type (VARCHAR|TIMESTAMP|DATE)[^.]*",
     "The two sides have different types. Compare text month columns ('YYYY-MM') with text like '2025-03', "
     "and date columns with DATE '2025-03-01'."),
    (r"No function matches the given name and argument types '(year|month|quarter|date_trunc|strftime|date_part)\(",
     "That column is text, not a date. For a 'YYYY-MM' text column use left(col, 4) for the year and compare "
     "as text; otherwise CAST(col AS DATE) first."),
    (r"aggregate function calls cannot be nested",
     "Aggregates cannot be nested. Compute the inner aggregate in a CTE, then aggregate that."),
    (r"window functions are not allowed in (WHERE|HAVING)",
     "Compute the window function in a CTE, then filter on its result (or use QUALIFY)."),
    (r"syntax error at or near \"?(INTERVAL|interval)",
     "Write intervals as INTERVAL 3 MONTH or INTERVAL '3 months'."),
]


def dialect_hint(err: str) -> str:
    m = _MISSING_FUNC.search(err or "")
    if m:
        name = m.group(1).lower().split(".")[-1]
        for pattern, hint in _FUNCTIONS:
            if re.fullmatch(pattern, name):
                return f"HINT: {hint}"
        return "HINT: that function does not exist in DuckDB. Use standard SQL functions."
    for pattern, hint in _PATTERNS:
        if re.search(pattern, err or "", re.I):
            return f"HINT: {hint}"
    return ""
