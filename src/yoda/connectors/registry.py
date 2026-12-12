"""Build a connector from a source record."""

from __future__ import annotations

from yoda.connectors.base import Connector, ConnectorError
from yoda.connectors.files import CsvConnector, ExcelConnector, JsonConnector, ParquetConnector
from yoda.connectors.mongodb import MongoConnector
from yoda.connectors.sql import SqlConnector
from yoda.connectors.sqlite import SqliteConnector

FILE_KINDS = {"csv", "excel", "parquet", "json", "sqlite"}
SERVER_KINDS = {"postgres", "mysql", "mssql", "oracle", "mongodb"}


def make_connector(kind: str, location: str, options: dict | None = None, secret: str | None = None) -> Connector:
    options = options or {}
    if kind == "csv":
        return CsvConnector(location, options)
    if kind == "excel":
        return ExcelConnector(location, options)
    if kind == "parquet":
        return ParquetConnector(location, options)
    if kind == "json":
        return JsonConnector(location, options)
    if kind == "sqlite":
        return SqliteConnector(location, options)
    if kind in ("postgres", "mysql", "mssql", "oracle"):
        return SqlConnector(location, options, secret, kind=kind)
    if kind == "mongodb":
        return MongoConnector(location, options, secret)
    raise ConnectorError(f"no connector for kind {kind!r} (reported only)")
