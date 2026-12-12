"""Compact text rendering of DataFrames for model context."""

from __future__ import annotations

import pandas as pd


def _cell(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    if isinstance(v, float):
        return f"{v:,.2f}" if abs(v) >= 1000 else f"{v:.4g}" if abs(v) < 0.01 and v != 0 else f"{v:.2f}"
    if hasattr(v, "isoformat"):
        s = v.isoformat()
        return s[:10] if s.endswith("T00:00:00") or len(s) == 19 and s.endswith("00:00:00") else s[:19]
    s = str(v).replace("|", "/").replace("\n", " ")
    return s[:60]


def df_to_markdown(df: pd.DataFrame, max_rows: int = 40, max_chars: int = 4000) -> str:
    if df.empty:
        return "(0 rows)"
    head = df.head(max_rows)
    cols = [str(c) for c in head.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in head.itertuples(index=False):
        lines.append("| " + " | ".join(_cell(v) for v in row) + " |")
        if sum(len(x) for x in lines) > max_chars:
            lines.append(f"… (truncated)")
            break
    if len(df) > len(head):
        lines.append(f"… {len(df) - len(head):,} more rows")
    return "\n".join(lines)
