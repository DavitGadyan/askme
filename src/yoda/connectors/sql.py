"""SQL server connectors via SQLAlchemy: PostgreSQL, MySQL/MariaDB, MS SQL Server, Oracle. Read-only sessions."""

from __future__ import annotations

from urllib.parse import quote_plus, urlsplit

import pandas as pd
import sqlalchemy as sa

from yoda.connectors.base import Connector, ConnectorError, DatasetRef

DRIVERS = {
    "postgres": "postgresql+psycopg",
    "mysql": "mysql+pymysql",
    "mssql": "mssql+pymssql",
    "oracle": "oracle+oracledb",
}
SYSTEM_SCHEMAS = {
    "information_schema", "pg_catalog", "pg_toast", "mysql", "performance_schema", "sys", "guest",
    "INFORMATION_SCHEMA", "db_owner", "db_accessadmin", "db_securityadmin", "db_ddladmin", "db_backupoperator",
    "db_datareader", "db_datawriter", "db_denydatareader", "db_denydatawriter", "SYS", "SYSTEM", "XDB", "OUTLN",
}
UPDATED_COLS = ("updated_at", "modified_at", "last_modified", "updated", "modified", "created_at")


def build_url(kind: str, options: dict, secret: str | None) -> str:
    """Prefer a full DSN stored as secret; otherwise compose from options + password."""
    if secret and "://" in secret:
        scheme, rest = secret.split("://", 1)
        base = scheme.split("+")[0].lower()
        base = {"postgresql": "postgres", "mariadb": "mysql"}.get(base, base)
        return f"{DRIVERS.get(base, scheme)}://{rest}"
    host = options.get("host", "127.0.0.1")
    port = options.get("port")
    user = options.get("user") or ""
    db = options.get("database") or ""
    auth = ""
    if user:
        auth = quote_plus(user)
        if secret:
            auth += ":" + quote_plus(secret)
        auth += "@"
    hostport = f"{host}:{port}" if port else host
    if kind == "oracle" and db:
        return f"{DRIVERS[kind]}://{auth}{hostport}/?service_name={db}"
    return f"{DRIVERS[kind]}://{auth}{hostport}/{db}"


def _read_only_engine(url: str, kind: str) -> sa.Engine:
    connect_args: dict = {}
    if kind == "postgres":
        connect_args = {"options": "-c default_transaction_read_only=on", "connect_timeout": 10}
    elif kind == "mysql":
        connect_args = {"connect_timeout": 10}
    eng = sa.create_engine(url, connect_args=connect_args, pool_pre_ping=True)

    if kind == "mysql":
        @sa.event.listens_for(eng, "connect")
        def _ro(dbapi_con, _):  # noqa: ANN001
            cur = dbapi_con.cursor()
            cur.execute("SET SESSION TRANSACTION READ ONLY")
            cur.close()
    return eng


class SqlConnector(Connector):
    def __init__(self, location, options=None, secret=None, kind: str = "postgres"):
        super().__init__(location, options, secret)
        self.kind = kind
        self._engine: sa.Engine | None = None

    @property
    def engine(self) -> sa.Engine:
        if self._engine is None:
            self._engine = _read_only_engine(build_url(self.kind, self.options, self.secret), self.kind)
        return self._engine

    def test(self) -> None:
        try:
            with self.engine.connect() as c:
                c.execute(sa.text("SELECT 1" if self.kind != "oracle" else "SELECT 1 FROM dual"))
        except Exception as e:
            raise ConnectorError(str(e).splitlines()[0]) from e

    def databases(self) -> list[str]:
        """List databases on the server (postgres/mysql) so the user can pick one."""
        q = {
            "postgres": "SELECT datname FROM pg_database WHERE NOT datistemplate ORDER BY 1",
            "mysql": "SHOW DATABASES",
            "mssql": "SELECT name FROM sys.databases WHERE database_id > 4",
        }.get(self.kind)
        if not q:
            return []
        with self.engine.connect() as c:
            names = [r[0] for r in c.execute(sa.text(q))]
        return [n for n in names if n not in SYSTEM_SCHEMAS and n != "postgres"]

    def list_datasets(self) -> list[DatasetRef]:
        insp = sa.inspect(self.engine)
        wanted = self.options.get("schemas")
        refs: list[DatasetRef] = []
        default = insp.default_schema_name
        for schema in insp.get_schema_names():
            if schema in SYSTEM_SCHEMAS or schema.startswith("pg_"):
                continue
            if wanted and schema not in wanted:
                continue
            names = insp.get_table_names(schema=schema) + insp.get_view_names(schema=schema)
            for t in names:
                name = t if schema == default else f"{schema}_{t}"
                refs.append(DatasetRef(name, f"{schema}.{t}", {"schema": schema, "table": t}))
        return refs

    def _table(self, ref: DatasetRef) -> sa.Table:
        return sa.Table(ref.meta["table"], sa.MetaData(), schema=ref.meta["schema"])

    def read(self, ref, limit=None, chunk_rows=50_000):
        t = self._table(ref)
        stmt = sa.select(sa.text("*")).select_from(t)
        if limit:
            stmt = stmt.limit(limit)
        with self.engine.connect().execution_options(stream_results=True) as c:
            for chunk in pd.read_sql(stmt, c, chunksize=chunk_rows):
                yield chunk

    def fingerprint(self, ref):
        try:
            insp = sa.inspect(self.engine)
            cols = [c["name"] for c in insp.get_columns(ref.meta["table"], schema=ref.meta["schema"])]
            upd = next((c for c in UPDATED_COLS if c in cols), None)
            t = self._table(ref)
            sel = [sa.func.count()]
            if upd:
                sel.append(sa.func.max(sa.column(upd)))
            with self.engine.connect() as c:
                row = c.execute(sa.select(*sel).select_from(t)).one()
            return ":".join(str(v) for v in row)
        except Exception:
            return None

    def close(self) -> None:
        if self._engine is not None:
            self._engine.dispose()


def parse_host_port(location: str) -> tuple[str, int | None]:
    if "://" in location:
        u = urlsplit(location)
        return u.hostname or "127.0.0.1", u.port
    host, _, port = location.rpartition(":")
    return (host or location), int(port) if port.isdigit() else None
