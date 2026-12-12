"""Discovery result type."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class Candidate:
    kind: str  # csv|excel|parquet|json|sqlite|access|postgres|mysql|mssql|mongodb|oracle|redis|...
    location: str  # path, host:port, or DSN (password masked)
    origin: str  # file|localhost|envfile|docker|network|manual
    size_bytes: int | None = None
    mtime: datetime | None = None
    preview: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)
    confidence: str = "high"
    secret: str | None = None  # raw DSN with password (moved to keyring on connect, never persisted plain)

    @property
    def supported(self) -> bool:
        return self.kind in INGESTIBLE


INGESTIBLE = {"csv", "excel", "parquet", "json", "sqlite", "postgres", "mysql", "mssql", "mongodb", "oracle"}

DB_PORTS: dict[int, str] = {
    5432: "postgres",
    3306: "mysql",
    1433: "mssql",
    27017: "mongodb",
    1521: "oracle",
    6379: "redis",
    9200: "elasticsearch",
    5984: "couchdb",
    8123: "clickhouse",
}
