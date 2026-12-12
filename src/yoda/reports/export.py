"""Export a result table to csv / xlsx / md / parquet / json."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from yoda.agent.format import df_to_markdown


def export(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext == ".csv":
        df.to_csv(path, index=False)
    elif ext in (".xlsx", ".xls"):
        df.to_excel(path.with_suffix(".xlsx"), index=False)
        path = path.with_suffix(".xlsx")
    elif ext == ".parquet":
        df.to_parquet(path, index=False)
    elif ext == ".json":
        df.to_json(path, orient="records", date_format="iso", indent=2)
    elif ext in (".md", ".markdown"):
        path.write_text(df_to_markdown(df, max_rows=100_000, max_chars=10**9) + "\n")
    else:
        raise ValueError("supported formats: .csv .xlsx .parquet .json .md")
    return path
