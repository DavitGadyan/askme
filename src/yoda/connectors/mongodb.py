"""MongoDB connector: sample + stream documents, flatten nested objects, split arrays of objects into child tables."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pandas as pd

from yoda.connectors.base import Connector, ConnectorError, DatasetRef

SYSTEM_DBS = {"admin", "local", "config"}


def _scalar(v: Any) -> Any:
    try:
        from bson import Decimal128, ObjectId

        if isinstance(v, ObjectId):
            return str(v)
        if isinstance(v, Decimal128):
            return float(v.to_decimal())
    except ImportError:
        pass
    if isinstance(v, bytes):
        return v.hex()
    return v


def flatten_doc(doc: dict, prefix: str = "", sep: str = "__") -> tuple[dict, dict[str, list[dict]]]:
    """Flatten nested dicts; return (row, children) where children maps field path -> list of sub-docs."""
    row: dict[str, Any] = {}
    children: dict[str, list[dict]] = {}
    for k, v in doc.items():
        key = f"{prefix}{sep}{k}" if prefix else str(k)
        if isinstance(v, dict):
            sub, subch = flatten_doc(v, key, sep)
            row.update(sub)
            for ck, cv in subch.items():
                children.setdefault(ck, []).extend(cv)
        elif isinstance(v, list):
            if v and all(isinstance(x, dict) for x in v):
                children.setdefault(key, []).extend(v)
            else:
                row[key] = json.dumps([_scalar(x) for x in v], default=str)
        else:
            row[key] = _scalar(v)
    return row, children


def flatten_docs(docs: list[dict], sep: str = "__") -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows: list[dict] = []
    child_rows: dict[str, list[dict]] = {}
    for d in docs:
        row, children = flatten_doc(d, sep=sep)
        rows.append(row)
        pid = row.get("_id")
        for field, subdocs in children.items():
            for i, sd in enumerate(subdocs):
                r, _ = flatten_doc(sd, sep=sep)  # one level of child tables is enough for BI
                child_rows.setdefault(field, []).append({"_parent_id": pid, "_idx": i, **r})
    main = pd.DataFrame(rows)
    return main, {f: pd.DataFrame(r) for f, r in child_rows.items()}


class MongoConnector(Connector):
    kind = "mongodb"

    def __init__(self, location, options=None, secret=None, client=None):
        super().__init__(location, options, secret)
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from pymongo import MongoClient

            uri = self.secret if self.secret and "://" in self.secret else self._uri()
            self._client = MongoClient(uri, serverSelectionTimeoutMS=4000, readPreference="secondaryPreferred")
        return self._client

    def _uri(self) -> str:
        from urllib.parse import quote_plus

        host = self.options.get("host", "127.0.0.1")
        port = self.options.get("port", 27017)
        user = self.options.get("user")
        auth = f"{quote_plus(user)}:{quote_plus(self.secret or '')}@" if user else ""
        return f"mongodb://{auth}{host}:{port}/"

    def test(self) -> None:
        try:
            self.client.admin.command("ping")
        except Exception as e:
            raise ConnectorError(str(e).splitlines()[0]) from e

    def _dbs(self) -> list[str]:
        if self.options.get("database"):
            return [self.options["database"]]
        return [d for d in self.client.list_database_names() if d not in SYSTEM_DBS]

    def list_datasets(self) -> list[DatasetRef]:
        refs: list[DatasetRef] = []
        dbs = self._dbs()
        for db in dbs:
            for coll in self.client[db].list_collection_names():
                if coll.startswith("system."):
                    continue
                name = coll if len(dbs) == 1 else f"{db}_{coll}"
                refs.append(DatasetRef(name, f"{db}.{coll}", {"db": db, "collection": coll}))
        return refs

    def read(self, ref, limit=None, chunk_rows=50_000) -> Iterator[pd.DataFrame]:
        """Yields main-table chunks; child tables are exposed via read_with_children."""
        for main, _ in self.read_with_children(ref, limit, chunk_rows):
            yield main

    def read_with_children(self, ref, limit=None, chunk_rows=20_000):
        coll = self.client[ref.meta["db"]][ref.meta["collection"]]
        cur = coll.find({}, limit=limit or 0, batch_size=min(chunk_rows, 5000))
        buf: list[dict] = []
        for doc in cur:
            buf.append(doc)
            if len(buf) >= chunk_rows:
                yield flatten_docs(buf)
                buf = []
        if buf:
            yield flatten_docs(buf)

    def fingerprint(self, ref):
        try:
            coll = self.client[ref.meta["db"]][ref.meta["collection"]]
            n = coll.estimated_document_count()
            last = coll.find_one(sort=[("_id", -1)], projection={"_id": 1})
            ts = last["_id"].generation_time.isoformat() if last and hasattr(last["_id"], "generation_time") else ""
            return f"{n}:{ts}"
        except Exception:
            return None

    def close(self) -> None:
        if self._client is not None:
            self._client.close()


