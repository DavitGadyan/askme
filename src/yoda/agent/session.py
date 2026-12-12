"""Session: shared state for CLI, tools and agents (workspace, warehouse, catalog, last result)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd

from yoda.agent.guard import GuardError, ensure_limit
from yoda.audit import audit
from yoda.config import Settings, Workspace, load_settings
from yoda.store.catalog import Catalog
from yoda.store.retrieval import SchemaIndex
from yoda.store.warehouse import Warehouse


_FEEDBACK_LOCK = threading.Lock()


@dataclass
class QueryResult:
    sql: str
    df: pd.DataFrame
    total_rows: int
    elapsed_s: float


@dataclass
class Session:
    ws: Workspace
    settings: Settings
    wh: Warehouse = field(init=False)
    catalog: Catalog = field(init=False)
    _index: SchemaIndex | None = field(default=None, init=False)
    last_result: QueryResult | None = field(default=None, init=False)
    last_chart: Path | None = field(default=None, init=False)
    queries: list[QueryResult] = field(default_factory=list, init=False)
    _feedback: object | None = field(default=None, init=False)

    def __post_init__(self):
        self.wh = Warehouse(self.ws.warehouse_path)
        self.catalog = Catalog(self.wh)

    @classmethod
    def open(cls, root: Path | str | None = None) -> "Session":
        ws = Workspace(root)
        return cls(ws, load_settings(ws))

    @property
    def index(self) -> SchemaIndex:
        if self._index is None:
            self._index = SchemaIndex(self.catalog)
            self.refresh_usage()
        return self._index

    def invalidate(self) -> None:
        self._index = None

    @property
    def feedback(self):
        """The feedback store (None when learning is switched off)."""
        if not self.settings.learn.enabled:
            return None
        with _FEEDBACK_LOCK:  # tools run in parallel threads; open the store once
            if self._feedback is None:
                from yoda.learn.store import FeedbackStore

                self._feedback = FeedbackStore(self.ws.feedback_path)
        return self._feedback

    def refresh_usage(self) -> None:
        """Let schema search prefer tables that have answered this user's questions well."""
        if self._index is not None and self.feedback is not None:
            self._index.usage = self.feedback.table_usage()
            self._index.usage_boost = self.settings.learn.usage_boost

    def tables_in(self, sql: str) -> list[str]:
        """Warehouse tables a query reads (fully qualified), ignoring CTE names."""
        try:
            import sqlglot
            from sqlglot import exp

            tree = sqlglot.parse_one(sql, read="duckdb")
        except Exception:  # noqa: BLE001 - best effort
            return []
        ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
        out: list[str] = []
        for t in tree.find_all(exp.Table):
            if t.name in ctes and not t.db:
                continue
            fqn = self.catalog.resolve_table(".".join(p for p in (t.db, t.name) if p))
            if fqn and fqn not in out:
                out.append(fqn)
        return out

    def query(self, sql: str, *, max_rows: int = 10_000) -> QueryResult:
        """Guarded, read-only query against the warehouse."""
        try:
            safe = ensure_limit(sql, max_rows)
        except GuardError as e:
            audit(self.ws.audit_path, "sql_rejected", sql=sql, reason=str(e))
            raise
        con = self.wh.cursor()
        t0 = time.time()
        try:
            df = con.execute(safe).df()
        except duckdb.Error as e:
            audit(self.ws.audit_path, "sql_error", sql=sql, error=str(e)[:300])
            raise
        finally:
            con.close()
        res = QueryResult(sql=sql.strip().rstrip(";"), df=df, total_rows=len(df), elapsed_s=time.time() - t0)
        audit(self.ws.audit_path, "sql", sql=res.sql, rows=res.total_rows, ms=int(res.elapsed_s * 1000))
        self.last_result = res
        self.queries.append(res)
        return res

    def facts_text(self) -> str:
        facts = self.catalog.facts()
        return "\n".join(f"- {f}" for f in facts)
