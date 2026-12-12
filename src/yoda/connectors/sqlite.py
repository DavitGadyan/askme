"""SQLite connector (pure-python sqlite3, read-only URI)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from yoda.connectors.base import Connector, ConnectorError, DatasetRef
from yoda.connectors.files import coerce_types
from yoda.util import qident


class SqliteConnector(Connector):
    kind = "sqlite"

    def _con(self) -> sqlite3.Connection:
        path = Path(self.location.removeprefix("sqlite:///"))
        if not path.is_file():
            raise ConnectorError(f"sqlite file not found: {path}")
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        con.execute("PRAGMA query_only = ON")
        return con

    def test(self) -> None:
        con = self._con()
        try:
            con.execute("SELECT count(*) FROM sqlite_master").fetchone()
        except sqlite3.DatabaseError as e:
            raise ConnectorError(str(e)) from e
        finally:
            con.close()

    def list_datasets(self) -> list[DatasetRef]:
        con = self._con()
        try:
            rows = con.execute(
                "SELECT name, type FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        finally:
            con.close()
        return [DatasetRef(n, n, {"type": t}) for n, t in rows]

    def read(self, ref, limit=None, chunk_rows=50_000):
        con = self._con()
        try:
            q = f"SELECT * FROM {qident(ref.original)}" + (f" LIMIT {int(limit)}" if limit else "")
            for chunk in pd.read_sql_query(q, con, chunksize=chunk_rows):
                yield coerce_types(chunk)
        finally:
            con.close()

    def fingerprint(self, ref):
        p = Path(self.location.removeprefix("sqlite:///"))
        st = p.stat()
        return f"{st.st_size}:{int(st.st_mtime)}"
