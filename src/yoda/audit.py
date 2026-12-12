"""Append-only audit log of executed SQL and sensitive actions. Never contains secrets."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def audit(path: Path | None, action: str, **fields) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "action": action, **fields}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except OSError:
        pass
