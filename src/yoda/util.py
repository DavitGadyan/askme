"""Small shared helpers."""

from __future__ import annotations

import re
import unicodedata

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def slugify(text: str, max_len: int = 63) -> str:
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    text = _CAMEL.sub("_", text)
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    if not text:
        text = "col"
    if text[0].isdigit():
        text = "t_" + text
    return text[:max_len].rstrip("_")


def unique_names(names: list[str], max_len: int = 63) -> list[str]:
    out: list[str] = []
    seen: dict[str, int] = {}
    for n in names:
        base = slugify(n, max_len) if n is not None and str(n).strip() and not str(n).startswith("Unnamed") else "col"
        name = base
        while name in seen:
            seen[base] += 1
            name = f"{base}_{seen[base]}"
        seen.setdefault(name, 1)
        out.append(name)
    return out


def qident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def human_int(n: int | float | None) -> str:
    return "?" if n is None else f"{int(n):,}"


def human_bytes(n: int | None) -> str:
    if n is None:
        return ""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"
