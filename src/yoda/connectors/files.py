"""File connectors: CSV/TSV, Excel, Parquet, JSON."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import duckdb
import pandas as pd

from yoda.connectors.base import Connector, ConnectorError, DatasetRef


def _file_fp(path: Path) -> str:
    st = path.stat()
    return f"{st.st_size}:{int(st.st_mtime)}"


class _FileConnector(Connector):
    @property
    def path(self) -> Path:
        return Path(self.location)

    def test(self) -> None:
        if not self.path.is_file():
            raise ConnectorError(f"file not found: {self.path}")

    def fingerprint(self, ref: DatasetRef) -> str | None:
        return _file_fp(self.path)


class CsvConnector(_FileConnector):
    kind = "csv"

    def list_datasets(self) -> list[DatasetRef]:
        return [DatasetRef(self.path.stem, self.path.name)]

    def read(self, ref, limit=None, chunk_rows=50_000) -> Iterator[pd.DataFrame]:
        # DuckDB's sniffer is robust (delimiters, quoting, types); fall back to pandas with encodings.
        try:
            con = duckdb.connect()
            q = "SELECT * FROM read_csv_auto(?, sample_size=?, normalize_names=false, ignore_errors=true)"
            sample = -1 if self.path.stat().st_size < 50 * 1024**2 else 20_480
            if limit:
                q += f" LIMIT {int(limit)}"
            rel = con.execute(q, [str(self.path), sample])
            while True:
                df = rel.fetch_df_chunk(max(1, chunk_rows // 2048))
                if df is None or df.empty:
                    break
                yield df
            con.close()
            return
        except duckdb.Error:
            pass
        sep = "\t" if self.path.suffix.lower() == ".tsv" else None
        for enc in ("utf-8", "cp1252", "latin-1"):
            try:
                reader = pd.read_csv(self.path, sep=sep, engine="python", encoding=enc, chunksize=chunk_rows,
                                     nrows=limit)
                for chunk in reader:
                    yield chunk
                return
            except UnicodeDecodeError:
                continue
        raise ConnectorError(f"could not parse {self.path}")


def detect_header(raw: pd.DataFrame) -> int:
    """Index of the header row in a sheet read with header=None."""
    if raw.empty:
        return 0
    max_cols = raw.notna().sum(axis=1).max()
    for i in range(min(len(raw), 30)):
        row = raw.iloc[i]
        nn = row.notna().sum()
        if nn == 0 or nn < 0.5 * max_cols:
            continue
        strs = sum(isinstance(v, str) for v in row if pd.notna(v))
        if strs >= 0.6 * nn:
            return i
    return 0


def tidy_sheet(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    if raw.empty:
        return raw
    raw = raw.reset_index(drop=True)
    h = detect_header(raw)
    header = raw.iloc[h].ffill().tolist()  # merged header cells
    df = raw.iloc[h + 1:].reset_index(drop=True)
    df.columns = [str(c).strip() if pd.notna(c) else f"col_{i}" for i, c in enumerate(header)]
    df = df.dropna(how="all")
    # drop trailing "Total" style rows only when first column says total
    if len(df) and isinstance(df.iloc[-1, 0], str) and df.iloc[-1, 0].strip().lower() in ("total", "grand total"):
        df = df.iloc[:-1]
    return df.infer_objects()


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        s = df[c]
        if s.dtype != object:
            continue
        nn = s.dropna()
        if nn.empty:
            continue
        num = pd.to_numeric(nn, errors="coerce")
        if num.notna().mean() >= 0.98:
            df[c] = pd.to_numeric(s, errors="coerce")
            continue
        if nn.map(lambda v: hasattr(v, "year")).mean() >= 0.8:
            df[c] = pd.to_datetime(s, errors="coerce")
            continue
        if nn.map(lambda v: isinstance(v, str)).all():
            sample = nn.head(200)
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.8 and sample.str.contains(r"\d", regex=True).all():
                df[c] = pd.to_datetime(s, errors="coerce", format="mixed")
    return df


class ExcelConnector(_FileConnector):
    kind = "excel"

    def list_datasets(self) -> list[DatasetRef]:
        try:
            xl = pd.ExcelFile(self.path)
        except Exception as e:
            raise ConnectorError(f"cannot open workbook {self.path.name}: {e}") from e
        sheets = xl.sheet_names
        xl.close()
        single = len(sheets) == 1
        return [DatasetRef(self.path.stem if single else f"{self.path.stem}_{s}", s, {"sheet": s}) for s in sheets]

    def read(self, ref, limit=None, chunk_rows=50_000) -> Iterator[pd.DataFrame]:
        raw = pd.read_excel(self.path, sheet_name=ref.meta["sheet"], header=None)
        df = coerce_types(tidy_sheet(raw))
        if limit:
            df = df.head(limit)
        if not df.empty:
            yield df


class ParquetConnector(_FileConnector):
    kind = "parquet"

    def list_datasets(self) -> list[DatasetRef]:
        return [DatasetRef(self.path.stem, self.path.name)]

    def read(self, ref, limit=None, chunk_rows=50_000):
        con = duckdb.connect()
        q = "SELECT * FROM read_parquet(?)" + (f" LIMIT {int(limit)}" if limit else "")
        rel = con.execute(q, [str(self.path)])
        while True:
            df = rel.fetch_df_chunk(max(1, chunk_rows // 2048))
            if df is None or df.empty:
                break
            yield df
        con.close()


class JsonConnector(_FileConnector):
    kind = "json"

    def list_datasets(self) -> list[DatasetRef]:
        return [DatasetRef(self.path.stem, self.path.name)]

    def read(self, ref, limit=None, chunk_rows=50_000):
        try:
            con = duckdb.connect()
            q = "SELECT * FROM read_json_auto(?)" + (f" LIMIT {int(limit)}" if limit else "")
            df = con.execute(q, [str(self.path)]).df()
            con.close()
        except duckdb.Error:
            import json

            text = self.path.read_text(errors="ignore")
            try:
                data = json.loads(text)
            except ValueError:
                data = [json.loads(line) for line in text.splitlines() if line.strip()]
            if isinstance(data, dict):
                data = next((v for v in data.values() if isinstance(v, list)), [data])
            df = pd.json_normalize(data, sep="__")
            if limit:
                df = df.head(limit)
        if not df.empty:
            yield df
