"""Catalog CRUD on the _yoda schema."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from yoda.discovery.models import Candidate
from yoda.store.warehouse import Warehouse
from yoda.util import slugify


@dataclass
class Source:
    id: int
    name: str
    kind: str
    location: str
    origin: str
    status: str
    options: dict
    preview: dict
    size_bytes: int | None
    mtime: datetime | None
    last_sync: datetime | None
    error: str | None
    confidence: str | None

    @property
    def schema(self) -> str:
        return f"src_{self.name}"


SRC_COLS = "id, name, kind, location, origin, status, options, preview, size_bytes, mtime, last_sync, error, confidence"


def _row_to_source(r) -> Source:
    d = dict(zip([c.strip() for c in SRC_COLS.split(",")], r))
    d["options"] = json.loads(d["options"]) if d["options"] else {}
    d["preview"] = json.loads(d["preview"]) if d["preview"] else {}
    return Source(**d)


class Catalog:
    def __init__(self, wh: Warehouse):
        self.wh = wh

    @property
    def con(self):
        """A fresh cursor on whichever connection is open (thread-safe for concurrent tool calls)."""
        with self.wh._lock:
            if self.wh._con is None:
                base = self.wh.ro() if self.wh.path.exists() else self.wh.rw()
            else:
                base = self.wh._con
            return base.cursor()

    # -- sources -------------------------------------------------------------------------------------
    def _unique_name(self, base: str) -> str:
        base = slugify(base, 40) or "source"
        name, i = base, 2
        existing = {r[0] for r in self.wh.rw().execute("SELECT name FROM _yoda.sources").fetchall()}
        while name in existing:
            name, i = f"{base}_{i}", i + 1
        return name

    @staticmethod
    def suggest_name(c: Candidate) -> str:
        if c.origin == "file" or c.kind in ("csv", "excel", "parquet", "json", "sqlite"):
            p = Path(c.location)
            return f"{p.stem}_{p.suffix.lstrip('.')}"
        host = c.options.get("host") or c.location.split("@")[-1].split(":")[0].split("/")[0]
        db = c.options.get("database") or ""
        if "://" in c.location:
            db = c.location.rsplit("/", 1)[-1].split("?")[0] or db
        host = "local" if host in ("127.0.0.1", "localhost", "::1") else host
        return "_".join(x for x in (c.kind, host, db) if x)

    def upsert_candidate(self, c: Candidate) -> tuple[Source, bool]:
        """Insert a discovered candidate or refresh an existing one with the same location. Returns (src, new)."""
        con = self.wh.rw()
        row = con.execute(f"SELECT {SRC_COLS} FROM _yoda.sources WHERE location = ?", [c.location]).fetchone()
        if row:
            con.execute("UPDATE _yoda.sources SET size_bytes=?, mtime=?, preview=? WHERE id=?",
                        [c.size_bytes, c.mtime, json.dumps(c.preview, default=str), row[0]])
            return self.get(row[0]), False
        status = "connected" if c.kind in ("csv", "excel", "parquet", "json", "sqlite") else (
            "discovered" if c.supported else "unsupported")
        name = self._unique_name(self.suggest_name(c))
        con.execute(
            "INSERT INTO _yoda.sources (name, kind, location, origin, status, options, preview, size_bytes, mtime,"
            " confidence) VALUES (?,?,?,?,?,?,?,?,?,?)",
            [name, c.kind, c.location, c.origin, status, json.dumps(c.options), json.dumps(c.preview, default=str),
             c.size_bytes, c.mtime, c.confidence],
        )
        return self.get(name), True

    def get(self, key: int | str) -> Source:
        con = self.wh.rw().cursor() if self.wh._mode != "ro" else self.con
        if isinstance(key, int) or (isinstance(key, str) and key.isdigit()):
            row = con.execute(f"SELECT {SRC_COLS} FROM _yoda.sources WHERE id = ?", [int(key)]).fetchone()
        else:
            row = con.execute(f"SELECT {SRC_COLS} FROM _yoda.sources WHERE name = ?", [key]).fetchone()
        if not row:
            raise KeyError(f"no source {key!r}. See `yoda sources list`.")
        return _row_to_source(row)

    def sources(self) -> list[Source]:
        if not self.wh.path.exists():
            return []
        rows = self.con.execute(f"SELECT {SRC_COLS} FROM _yoda.sources ORDER BY id").fetchall()
        return [_row_to_source(r) for r in rows]

    def update_source(self, sid: int, **fields: Any) -> None:
        if not fields:
            return
        con = self.wh.rw()
        sets, vals = [], []
        for k, v in fields.items():
            sets.append(f"{k} = ?")
            vals.append(json.dumps(v, default=str) if k in ("options", "preview") else v)
        con.execute(f"UPDATE _yoda.sources SET {', '.join(sets)} WHERE id = ?", [*vals, sid])

    def remove_source(self, sid: int, purge: bool = False) -> None:
        src = self.get(sid)
        con = self.wh.rw()
        fqns = [r[0] for r in con.execute("SELECT table_fqn FROM _yoda.tables WHERE source_id=?", [sid]).fetchall()]
        for f in fqns:
            con.execute("DELETE FROM _yoda.columns WHERE table_fqn=?", [f])
        con.execute("DELETE FROM _yoda.tables WHERE source_id=?", [sid])
        if purge:
            self.wh.drop_schema(src.schema)
        con.execute("DELETE FROM _yoda.sources WHERE id=?", [sid])

    # -- tables ---------------------------------------------------------------------------------------
    def record_table(self, fqn: str, source_id: int, original: str, info: dict, cols: list[dict],
                     description: str, fingerprint: str | None) -> None:
        con = self.wh.rw()
        con.execute("DELETE FROM _yoda.columns WHERE table_fqn=?", [fqn])
        con.execute("DELETE FROM _yoda.tables WHERE table_fqn=?", [fqn])
        con.execute(
            "INSERT INTO _yoda.tables VALUES (?,?,?,?,?,?,?,current_timestamp,?)",
            [fqn, source_id, original, info["row_count"], info["column_count"], description,
             json.dumps(info["sample_rows"], default=str), fingerprint],
        )
        con.executemany(
            "INSERT INTO _yoda.columns VALUES (?,?,?,?,?,?,?,?,?,?)",
            [[fqn, c["column_name"], c["original_name"], c["data_type"], c["null_pct"], c["distinct_count"],
              c["min_value"], c["max_value"], json.dumps(c["top_values"], default=str), c["semantic_type"]]
             for c in cols],
        )

    def set_description(self, fqn: str, description: str) -> None:
        self.wh.rw().execute("UPDATE _yoda.tables SET description=? WHERE table_fqn=?", [description, fqn])

    def tables(self, source_id: int | None = None) -> list[dict]:
        if not self.wh.path.exists():
            return []
        q = ("SELECT t.table_fqn, t.source_id, t.original_name, t.row_count, t.column_count, t.description, "
             "t.ingested_at, t.fingerprint, s.name AS source_name, s.kind FROM _yoda.tables t "
             "LEFT JOIN _yoda.sources s ON s.id = t.source_id")
        params: list = []
        if source_id is not None:
            q += " WHERE t.source_id = ?"
            params.append(source_id)
        cur = self.con.execute(q + " ORDER BY t.table_fqn", params)
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur.fetchall()]

    def table(self, fqn: str) -> dict | None:
        fqn = self.resolve_table(fqn)
        if fqn is None:
            return None
        cur = self.con.execute("SELECT * FROM _yoda.tables WHERE table_fqn=?", [fqn])
        names = [d[0] for d in cur.description]
        row = cur.fetchone()
        return dict(zip(names, row)) if row else None

    def columns(self, fqn: str) -> list[dict]:
        cur = self.con.execute("SELECT * FROM _yoda.columns WHERE table_fqn=? ORDER BY rowid", [fqn])
        names = [d[0] for d in cur.description]
        out = []
        for r in cur.fetchall():
            d = dict(zip(names, r))
            d["top_values"] = json.loads(d["top_values"]) if d["top_values"] else []
            out.append(d)
        return out

    def resolve_table(self, name: str) -> str | None:
        """Accept 'schema.table', 'table', or original names (case-insensitive)."""
        name = name.strip().strip('"').replace('"."', ".")
        fqns = [r[0] for r in self.con.execute("SELECT table_fqn FROM _yoda.tables").fetchall()]
        low = name.lower()
        for f in fqns:
            if f.lower() == low:
                return f
        matches = [f for f in fqns if f.split(".", 1)[1].lower() == low]
        if len(matches) >= 1:
            return matches[0]
        orig = self.con.execute("SELECT table_fqn FROM _yoda.tables WHERE lower(original_name)=?", [low]).fetchone()
        return orig[0] if orig else None

    # -- facts ----------------------------------------------------------------------------------------
    def add_fact(self, text: str) -> None:
        self.wh.rw().execute("INSERT INTO _yoda.facts (text) VALUES (?)", [text])

    def facts(self) -> list[str]:
        if not self.wh.path.exists():
            return []
        return [r[0] for r in self.con.execute("SELECT text FROM _yoda.facts ORDER BY id").fetchall()]

    def clear_facts(self) -> None:
        self.wh.rw().execute("DELETE FROM _yoda.facts")

    def stats(self) -> dict:
        if not self.wh.path.exists():
            return {"sources": 0, "tables": 0, "rows": 0}
        s = self.con.execute("SELECT count(*) FROM _yoda.sources").fetchone()[0]
        t, r = self.con.execute("SELECT count(*), coalesce(sum(row_count),0) FROM _yoda.tables").fetchone()
        return {"sources": s, "tables": t, "rows": int(r)}
