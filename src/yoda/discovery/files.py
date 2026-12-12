"""Filesystem walker that finds spreadsheets, flat files and SQLite databases."""

from __future__ import annotations

import csv
import os
import sqlite3
from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path

from yoda.discovery.models import Candidate

EXT_KIND = {
    ".xlsx": "excel", ".xlsm": "excel", ".xls": "excel", ".ods": "excel",
    ".csv": "csv", ".tsv": "csv", ".txt": "csv",
    ".parquet": "parquet",
    ".json": "json", ".jsonl": "json", ".ndjson": "json",
    ".sqlite": "sqlite", ".sqlite3": "sqlite", ".db": "sqlite", ".db3": "sqlite",
    ".accdb": "access", ".mdb": "access",
}

IGNORE_DIRS = {
    ".git", "node_modules", ".venv", "venv", "env", "__pycache__", ".cache", ".npm", ".cargo", ".rustup",
    "site-packages", "dist", "build", ".Trash", "$RECYCLE.BIN", "Temp", "Caches", "snap", ".yoda",
    ".tox", ".mypy_cache", ".pytest_cache", ".gradle", ".m2", "Library", "AppData", ".local", ".conda",
    "anaconda3", "miniconda3", ".idea", ".vscode",
}

SQLITE_MAGIC = b"SQLite format 3\x00"


def default_roots(workspace: Path | None = None) -> list[Path]:
    home = Path.home()
    roots = [workspace] if workspace else []
    for name in ("Documents", "Desktop", "Downloads"):
        p = home / name
        if p.is_dir():
            roots.append(p)
    roots.extend(p for p in home.glob("OneDrive*") if p.is_dir())
    # de-dup nested
    out: list[Path] = []
    for r in roots:
        r = r.resolve()
        if not any(r == o or o in r.parents for o in out):
            out = [o for o in out if r not in o.parents] + [r]
    return out


def _is_sqlite(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(16) == SQLITE_MAGIC
    except OSError:
        return False


def _txt_is_delimited(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            sample = f.read(4096)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        lines = [ln for ln in sample.splitlines()[:5] if ln.strip()]
        return len(lines) >= 2 and all(ln.count(dialect.delimiter) >= 1 for ln in lines)
    except (csv.Error, OSError):
        return False


def preview(path: Path, kind: str) -> dict:
    try:
        if kind == "csv":
            with path.open("r", encoding="utf-8", errors="replace") as f:
                header = f.readline().strip()
            return {"header": header[:300]}
        if kind == "excel" and path.suffix.lower() in (".xlsx", ".xlsm"):
            from openpyxl import load_workbook

            wb = load_workbook(path, read_only=True)
            try:
                return {"sheets": wb.sheetnames[:30]}
            finally:
                wb.close()
        if kind == "sqlite":
            con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            try:
                rows = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
                return {"tables": [r[0] for r in rows][:50]}
            finally:
                con.close()
    except Exception as e:  # preview is best-effort
        return {"preview_error": str(e)[:200]}
    return {}


def classify(path: Path) -> str | None:
    kind = EXT_KIND.get(path.suffix.lower())
    if kind is None:
        return None
    if kind == "sqlite" and not _is_sqlite(path):
        return None
    if path.suffix.lower() == ".txt" and not _txt_is_delimited(path):
        return None
    if path.name.startswith("~$"):  # Office lock files
        return None
    return kind


def walk(
    roots: Iterable[Path],
    *,
    max_depth: int = 6,
    max_file_bytes: int = 2 * 1024**3,
    max_matches: int = 20_000,
    with_preview: bool = True,
) -> Iterator[Candidate]:
    seen = 0
    for root in roots:
        root = Path(root).expanduser()
        if root.is_file():
            entries = [(root, 0)]
        else:
            entries = None
        stack: list[tuple[Path, int]] = [(root, 0)] if entries is None else []
        for f, _ in entries or []:
            kind = classify(f)
            if kind:
                yield _candidate(f, kind, with_preview)
        while stack:
            d, depth = stack.pop()
            try:
                it = os.scandir(d)
            except OSError:
                continue
            with it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if depth + 1 > max_depth or e.name in IGNORE_DIRS or e.name.startswith("."):
                                continue
                            stack.append((Path(e.path), depth + 1))
                        elif e.is_file(follow_symlinks=False):
                            p = Path(e.path)
                            kind = classify(p)
                            if not kind:
                                continue
                            st = e.stat()
                            if st.st_size == 0 or st.st_size > max_file_bytes:
                                continue
                            yield _candidate(p, kind, with_preview, st)
                            seen += 1
                            if seen >= max_matches:
                                return
                    except OSError:
                        continue


def _candidate(p: Path, kind: str, with_preview: bool, st: os.stat_result | None = None) -> Candidate:
    st = st or p.stat()
    c = Candidate(
        kind=kind,
        location=str(p.resolve()),
        origin="file",
        size_bytes=st.st_size,
        mtime=datetime.fromtimestamp(st.st_mtime),
        preview=preview(p, kind) if with_preview else {},
    )
    if st.st_size > 200 * 1024**2:
        c.preview["large"] = True
    return c
