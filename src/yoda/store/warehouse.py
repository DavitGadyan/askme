"""DuckDB warehouse: one file per workspace. RW connection for ingestion, RO connection for queries."""

from __future__ import annotations

import threading
from pathlib import Path

import duckdb
import pandas as pd

from yoda.util import qident, unique_names

CATALOG_DDL = """
CREATE SCHEMA IF NOT EXISTS _yoda;
CREATE SEQUENCE IF NOT EXISTS _yoda.source_seq START 1;
CREATE TABLE IF NOT EXISTS _yoda.sources (
  id INTEGER PRIMARY KEY DEFAULT nextval('_yoda.source_seq'),
  name TEXT UNIQUE, kind TEXT, location TEXT, origin TEXT, status TEXT,
  options JSON, preview JSON, size_bytes BIGINT, mtime TIMESTAMP,
  last_sync TIMESTAMP, error TEXT, confidence TEXT, created_at TIMESTAMP DEFAULT current_timestamp
);
CREATE TABLE IF NOT EXISTS _yoda.tables (
  table_fqn TEXT PRIMARY KEY, source_id INTEGER, original_name TEXT, row_count BIGINT, column_count INTEGER,
  description TEXT, sample_rows JSON, ingested_at TIMESTAMP, fingerprint TEXT
);
CREATE TABLE IF NOT EXISTS _yoda.columns (
  table_fqn TEXT, column_name TEXT, original_name TEXT, data_type TEXT, null_pct DOUBLE,
  distinct_count BIGINT, min_value TEXT, max_value TEXT, top_values JSON, semantic_type TEXT,
  PRIMARY KEY (table_fqn, column_name)
);
CREATE SEQUENCE IF NOT EXISTS _yoda.fact_seq START 1;
CREATE TABLE IF NOT EXISTS _yoda.facts (
  id INTEGER PRIMARY KEY DEFAULT nextval('_yoda.fact_seq'), text TEXT, created_at TIMESTAMP DEFAULT current_timestamp
);
"""


def normalize_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Sanitize column names; make object columns type-consistent. Returns (df, new->original names)."""
    original = [str(c) for c in df.columns]
    new = unique_names(original)
    df = df.copy()
    df.columns = new
    for c in df.columns:
        s = df[c]
        if s.dtype == object or str(s.dtype) == "str" or str(s.dtype).startswith("string"):
            nn = s.dropna()
            if nn.empty:
                df[c] = s.astype("string")
                continue
            types = {type(v) for v in nn.head(5000)}
            if len(types) > 1 or not types <= {str}:
                if all(t in (int, float, bool) for t in types):
                    df[c] = pd.to_numeric(s, errors="coerce")
                else:
                    df[c] = s.map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
    return df, dict(zip(new, original))


class Warehouse:
    def __init__(self, path: Path, attach_sql: list[str] | None = None):
        self.path = Path(path)
        self._con: duckdb.DuckDBPyConnection | None = None
        self._mode: str | None = None
        self._lock = threading.RLock()
        self.attach_sql = attach_sql or []

    # -- connections -------------------------------------------------------------------------------
    def rw(self) -> duckdb.DuckDBPyConnection:
        with self._lock:
            return self._rw()

    def cursor(self) -> duckdb.DuckDBPyConnection:
        """A per-call cursor on the read-only connection: safe to use from tool threads."""
        with self._lock:
            return self._ro().cursor()

    def _rw(self) -> duckdb.DuckDBPyConnection:
        if self._mode != "rw":
            self.close()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._con = duckdb.connect(str(self.path))
            self._con.execute(CATALOG_DDL)
            self._mode = "rw"
        assert self._con is not None
        return self._con

    def ro(self) -> duckdb.DuckDBPyConnection:
        """Read-only, sandboxed connection for agent/user queries."""
        with self._lock:
            return self._ro()

    def _ro(self) -> duckdb.DuckDBPyConnection:
        if self._mode != "ro":
            if not self.path.exists():
                self._rw()
            self.close()
            con = duckdb.connect(str(self.path), read_only=True)
            for stmt in self.attach_sql:  # live READ_ONLY attaches must happen before sandboxing
                try:
                    con.execute(stmt)
                except duckdb.Error:
                    pass
            try:
                con.execute("SET enable_external_access = false")
                con.execute("SET lock_configuration = true")
            except duckdb.InvalidInputException:
                # Another connection in this process already shares this database instance with a locked,
                # sandboxed configuration; verify instead of re-applying.
                ext = con.execute("SELECT current_setting('enable_external_access')").fetchone()[0]
                if ext:
                    con.close()
                    raise

            self._con, self._mode = con, "ro"
        assert self._con is not None
        return self._con

    def close(self) -> None:
        if self._con is not None:
            try:
                self._con.close()
            finally:
                self._con, self._mode = None, None

    # -- writes -------------------------------------------------------------------------------------
    def ensure_schema(self, schema: str) -> None:
        self.rw().execute(f"CREATE SCHEMA IF NOT EXISTS {qident(schema)}")

    def write_frames(self, schema: str, table: str, frames, *, max_rows: int | None = None) -> tuple[int, dict]:
        """Create/replace schema.table from an iterator of DataFrames. Returns (rows, colmap)."""
        con = self.rw()
        self.ensure_schema(schema)
        fqn = f"{qident(schema)}.{qident(table)}"
        rows, colmap, created = 0, {}, False
        tmp = f"{table}__loading"
        tmp_fqn = f"{qident(schema)}.{qident(tmp)}"
        con.execute(f"DROP TABLE IF EXISTS {tmp_fqn}")
        try:
            for df in frames:
                if df is None or df.empty:
                    continue
                if max_rows is not None and rows + len(df) > max_rows:
                    df = df.head(max_rows - rows)
                df, cm = normalize_frame(df)
                colmap.update(cm)
                con.register("_yoda_chunk", df)
                try:
                    if not created:
                        con.execute(f"CREATE TABLE {tmp_fqn} AS SELECT * FROM _yoda_chunk")
                        created = True
                    else:
                        con.execute(f"INSERT INTO {tmp_fqn} BY NAME SELECT * FROM _yoda_chunk")
                finally:
                    con.unregister("_yoda_chunk")
                rows += len(df)
                if max_rows is not None and rows >= max_rows:
                    break
            if not created:
                return 0, {}
            con.execute(f"DROP TABLE IF EXISTS {fqn}")
            con.execute(f"ALTER TABLE {tmp_fqn} RENAME TO {qident(table)}")
        except Exception:
            con.execute(f"DROP TABLE IF EXISTS {tmp_fqn}")
            raise
        return rows, colmap

    def drop_schema(self, schema: str) -> None:
        self.rw().execute(f"DROP SCHEMA IF EXISTS {qident(schema)} CASCADE")

    # -- reads --------------------------------------------------------------------------------------
    def user_tables(self) -> list[str]:
        con = (self._con or self.ro()).cursor()
        rows = con.execute(
            "SELECT table_schema || '.' || table_name FROM information_schema.tables "
            "WHERE table_schema NOT IN ('_yoda','information_schema','main','pg_catalog') "
            "AND table_catalog = current_database() ORDER BY 1"
        ).fetchall()
        return [r[0] for r in rows]
