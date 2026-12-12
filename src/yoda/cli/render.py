"""Rich rendering helpers for tables, agent events and answers."""

from __future__ import annotations

import json

import pandas as pd
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from yoda.util import human_bytes

console = Console(highlight=False)

STATUS_STYLE = {"connected": "green", "ingested": "bold green", "discovered": "yellow", "error": "red",
                "unsupported": "dim"}


def df_table(df: pd.DataFrame, max_rows: int = 20, title: str | None = None) -> Table:
    t = Table(title=title, header_style="bold #81C784", border_style="#2E7D32", show_lines=False)
    for c in df.columns:
        justify = "right" if pd.api.types.is_numeric_dtype(df[c]) else "left"
        t.add_column(str(c), justify=justify, overflow="fold", max_width=40)
    for row in df.head(max_rows).itertuples(index=False):
        cells = []
        for v in row:
            if v is None or (isinstance(v, float) and pd.isna(v)):
                cells.append("")
            elif isinstance(v, float):
                cells.append(f"{v:,.2f}")
            elif isinstance(v, int):
                cells.append(f"{v:,}" if abs(v) >= 10000 else str(v))
            else:
                cells.append(str(v)[:80])
        t.add_row(*cells)
    if len(df) > max_rows:
        t.caption = f"{len(df) - max_rows:,} more rows · /export to save"
    return t


def short_path(loc: str, width: int = 48) -> str:
    from pathlib import Path

    home = str(Path.home())
    if loc.startswith(home):
        loc = "~" + loc[len(home):]
    if len(loc) > width:
        loc = "…" + loc[-(width - 1):]
    return loc


def sources_table(sources) -> Table:
    t = Table(header_style="bold #81C784", border_style="#2E7D32")
    for c in ("id", "name", "kind", "location", "origin", "status", "size"):
        t.add_column(c, overflow="ellipsis", no_wrap=c != "location", max_width=50 if c == "location" else 24)
    for s in sources:
        t.add_row(str(s.id), s.name, s.kind, short_path(s.location), s.origin,
                  Text(s.status, style=STATUS_STYLE.get(s.status, "")), human_bytes(s.size_bytes))
    return t


def tables_table(rows) -> Table:
    t = Table(header_style="bold #81C784", border_style="#2E7D32")
    t.add_column("table", style="#26C6DA")
    t.add_column("rows", justify="right")
    t.add_column("description", overflow="fold", max_width=90)
    for r in rows:
        t.add_row(r["table_fqn"], f"{r['row_count']:,}", r["description"] or "")
    return t


class EventRenderer:
    """Turns agent events into terminal output."""

    def __init__(self, con: Console = console, verbose: bool = False):
        self.c = con
        self.verbose = verbose

    def __call__(self, kind: str, data: dict) -> None:
        indent = "    " if data.get("sub") else "  "
        if kind == "tool_call":
            name, args = data["name"], data.get("args", {})
            if name in ("run_sql", "make_chart") and "sql" in args:
                self.c.print(Text(f"{indent}⚙ {name}", style="dim #81C784"))
                self.c.print(Panel(Syntax(args["sql"].strip(), "sql", theme="ansi_dark", word_wrap=True),
                                   border_style="#2E7D32", padding=(0, 1), expand=False))
            elif name == "task":
                self.c.print(Text(f"{indent}⇢ subagent {args.get('subagent_type', '')}: "
                                  f"{str(args.get('description', ''))[:120]}", style="dim #26C6DA"))
            elif name == "write_todos":
                pass
            else:
                arg = ", ".join(f"{k}={json.dumps(v)[:60]}" for k, v in args.items())
                self.c.print(Text(f"{indent}⚙ {name}({arg})", style="dim #81C784"))
        elif kind == "tool_result":
            content = str(data.get("content", ""))
            if content.startswith("ERROR"):
                self.c.print(Text(f"{indent}✗ {content[:300]}", style="#EF5350"))
            elif self.verbose or data.get("name") in ("run_sql",):
                lines = content.splitlines()
                limit = 40 if self.verbose else 8
                shown = "\n".join(lines[:limit]) + ("\n…" if len(lines) > limit else "")
                self.c.print(Text(indent + shown.replace("\n", "\n" + indent), style="dim"))
            elif data.get("name") in ("make_chart", "save_report", "remember_fact"):
                self.c.print(Text(f"{indent}✓ {content[:200]}", style="#81C784"))
        elif kind == "todo":
            todos = data.get("todos") or []
            parts = []
            for td in todos:
                mark = {"completed": "☑", "in_progress": "▶"}.get(td.get("status"), "☐")
                parts.append(f"{mark} {td.get('content', '')}")
            if parts:
                self.c.print(Text("  plan: " + "  ".join(parts), style="dim #FFB300"))
        elif kind == "info":
            self.c.print(Text(f"  ℹ {data.get('text', '')}", style="dim yellow"))
        elif kind == "answer":
            self.c.print()
            self.c.print(Panel(Markdown(data["text"]), border_style="#43A047", title="[bold #81C784]yoda",
                               title_align="left", padding=(1, 2)))


def info_panel(title: str, rows: list[tuple[str, str]]) -> Panel:
    t = Table.grid(padding=(0, 2))
    t.add_column(style="dim")
    t.add_column()
    for k, v in rows:
        t.add_row(k, v)
    return Panel(Group(t), title=f"[bold #81C784]{title}", border_style="#2E7D32", title_align="left")
