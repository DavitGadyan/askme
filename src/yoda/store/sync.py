"""Ingestion: source -> connector -> warehouse tables -> profile -> catalog. Incremental via fingerprints."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from yoda.connectors.base import ConnectorError
from yoda.connectors.credentials import get_secret
from yoda.connectors.mongodb import MongoConnector
from yoda.connectors.registry import make_connector
from yoda.store.catalog import Catalog, Source
from yoda.store.profiler import describe_heuristic, profile_table
from yoda.store.warehouse import Warehouse
from yoda.util import slugify

ProgressFn = Callable[[str], None]


@dataclass
class IngestResult:
    source: str
    tables: list[tuple[str, int]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def connector_for(src: Source):
    secret = get_secret(src.name) if src.kind in ("postgres", "mysql", "mssql", "oracle", "mongodb") else None
    return make_connector(src.kind, src.location, src.options, secret)


def ingest_source(
    wh: Warehouse, cat: Catalog, src: Source, *, refresh: bool = False, max_rows: int | None = 5_000_000,
    chunk_rows: int = 50_000, progress: ProgressFn | None = None, describe: Callable[[str, str], str] | None = None,
) -> IngestResult:
    say = progress or (lambda _m: None)
    res = IngestResult(src.name)
    try:
        conn = connector_for(src)
        conn.test()
        refs = conn.list_datasets()
    except (ConnectorError, Exception) as e:  # noqa: BLE001 - surface any driver error to the user
        msg = str(e).splitlines()[0] if str(e) else type(e).__name__
        cat.update_source(src.id, status="error", error=msg[:500])
        res.errors.append(msg)
        return res

    existing = {t["table_fqn"]: t for t in cat.tables(src.id)}
    used: set[str] = set()
    for ref in refs:
        tname = slugify(ref.name)
        while tname in used:
            tname += "_2"
        used.add(tname)
        fqn = f"{src.schema}.{tname}"
        fp = conn.fingerprint(ref)
        if not refresh and fqn in existing:
            res.skipped.append(fqn)
            continue
        if refresh and fqn in existing and fp is not None and existing[fqn].get("fingerprint") == fp:
            res.skipped.append(fqn)
            continue
        say(f"reading {ref.original}")
        try:
            if isinstance(conn, MongoConnector):
                written = _ingest_mongo(wh, cat, src, conn, ref, tname, max_rows, chunk_rows, fp, describe)
                res.tables.extend(written)
                continue
            rows, colmap = wh.write_frames(src.schema, tname, conn.read(ref, limit=max_rows, chunk_rows=chunk_rows),
                                           max_rows=max_rows)
            if rows == 0:
                res.skipped.append(f"{fqn} (empty)")
                continue
            _profile_and_record(wh, cat, src, tname, ref.original, colmap, fp, describe)
            res.tables.append((fqn, rows))
        except Exception as e:  # noqa: BLE001
            res.errors.append(f"{ref.original}: {str(e).splitlines()[0][:300]}")
    conn.close()
    status = "ingested" if res.tables or res.skipped else ("error" if res.errors else "connected")
    cat.update_source(src.id, status=status, last_sync=datetime.now(),
                      error="; ".join(res.errors)[:500] if res.errors else None)
    return res


def _profile_and_record(wh, cat, src, tname, original, colmap, fp, describe):
    info, cols = profile_table(wh.rw(), src.schema, tname, colmap)
    fqn = f"{src.schema}.{tname}"
    desc = describe_heuristic(src.kind, original, src.location, info, cols)
    if describe is not None:
        try:
            better = describe(fqn, desc)
            if better:
                desc = better.strip().splitlines()[0][:300]
        except Exception:  # noqa: BLE001 - LLM description is optional
            pass
    cat.record_table(fqn, src.id, original, info, cols, desc, fp)


def _ingest_mongo(wh, cat, src, conn: MongoConnector, ref, tname, max_rows, chunk_rows, fp, describe):
    """Main collection table + child tables for arrays of sub-documents."""
    child_frames: dict[str, list] = {}

    def main_frames():
        for main, children in conn.read_with_children(ref, limit=max_rows, chunk_rows=min(chunk_rows, 20_000)):
            for k, df in children.items():
                child_frames.setdefault(k, []).append(df)
            yield main

    rows, colmap = wh.write_frames(src.schema, tname, main_frames(), max_rows=max_rows)
    out = []
    if rows:
        _profile_and_record(wh, cat, src, tname, ref.original, colmap, fp, describe)
        out.append((f"{src.schema}.{tname}", rows))
    for field_path, frames in child_frames.items():
        child = f"{tname}__{slugify(field_path, 40)}"
        n, cm = wh.write_frames(src.schema, child, iter(frames), max_rows=max_rows)
        if n:
            _profile_and_record(wh, cat, src, child, f"{ref.original}.{field_path}[]", cm, fp, describe)
            out.append((f"{src.schema}.{child}", n))
    return out


def ingest_all(wh, cat, sources: list[Source], **kw) -> list[IngestResult]:
    results = []
    for s in sources:
        if s.status in ("discovered", "unsupported"):
            continue
        results.append(ingest_source(wh, cat, s, **kw))
    return results
