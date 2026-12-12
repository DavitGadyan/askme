"""Find DB connection strings in .env / config files. Passwords are masked for display."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from yoda.discovery.files import IGNORE_DIRS
from yoda.discovery.models import Candidate

DSN_RE = re.compile(
    r"""(?P<dsn>(?:postgres(?:ql)?|mysql|mariadb|mssql|mongodb(?:\+srv)?|oracle|sqlite)(?:\+\w+)?://[^\s'"`<>]+)""",
    re.IGNORECASE,
)

CONFIG_GLOBS = (".env", "*.env", ".env.*", "docker-compose*.yml", "docker-compose*.yaml", "compose*.yml",
                "appsettings*.json", "settings.py", "config.yml", "config.yaml", "config.toml", "config.ini",
                "database.yml", "*.properties")

SCHEME_KIND = {"postgres": "postgres", "postgresql": "postgres", "mysql": "mysql", "mariadb": "mysql",
               "mssql": "mssql", "mongodb": "mongodb", "mongodb+srv": "mongodb", "oracle": "oracle",
               "sqlite": "sqlite"}


def mask(dsn: str) -> str:
    try:
        parts = urlsplit(dsn)
    except ValueError:
        return dsn
    if parts.password:
        netloc = parts.netloc.replace(f":{parts.password}@", ":****@")
        return urlunsplit(parts._replace(netloc=netloc))
    return dsn


def kind_of(dsn: str) -> str | None:
    scheme = dsn.split("://", 1)[0].lower()
    base = scheme.split("+")[0] if not scheme.startswith("mongodb+srv") else "mongodb+srv"
    return SCHEME_KIND.get(base)


def _config_files(root: Path, max_depth: int) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS and depth < max_depth
                       and (not d.startswith(".") or d == ".config")]
        for fn in filenames:
            p = Path(dirpath) / fn
            if any(p.match(g) for g in CONFIG_GLOBS):
                yield p


def scan_configs(roots: Iterable[Path], max_depth: int = 4) -> list[Candidate]:
    out: dict[str, Candidate] = {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for p in _config_files(root, max_depth):
            try:
                if p.stat().st_size > 1_000_000:
                    continue
                text = p.read_text(errors="ignore")
            except OSError:
                continue
            for m in DSN_RE.finditer(text):
                dsn = m.group("dsn").rstrip(",;)")
                if "${" in dsn or "{{" in dsn:  # template placeholders
                    continue
                kind = kind_of(dsn)
                if not kind:
                    continue
                masked = mask(dsn)
                if masked in out:
                    continue
                out[masked] = Candidate(kind=kind, location=masked, origin="envfile", secret=dsn,
                                        preview={"found_in": str(p)})
    return list(out.values())
