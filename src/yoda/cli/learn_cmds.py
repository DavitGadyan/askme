"""`yoda feedback …` and the shared helpers the REPL uses for /good, /bad, /fix, /suggest."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import duckdb
import typer
from rich.table import Table

from yoda.agent.guard import GuardError
from yoda.cli.render import console, df_table

feedback_app = typer.Typer(help="Rate answers, manage the example bank, export training data.")


def _store(s):
    store = s.feedback
    if store is None:
        console.print("[yellow]learning is switched off (learn.enabled = false)[/]")
        raise typer.Exit(1)
    return store


def _target(store, interaction_id: int | None) -> dict:
    it = store.interaction(interaction_id) if interaction_id else store.last_interaction()
    if it is None:
        console.print("[yellow]no answer to rate yet: ask a question first[/]")
        raise typer.Exit(1)
    return it


def rate(s, rating: int, reason: str = "", interaction_id: int | None = None) -> None:
    store = _store(s)
    it = _target(store, interaction_id)
    store.add_feedback(it["id"], rating, reason=reason)
    s.refresh_usage()
    q = it["question"][:70]
    if rating > 0:
        note = "saved as a verified example for similar questions" if it.get("sql") else "noted"
        console.print(f"[green]👍[/] “{q}”: {note}")
    else:
        console.print(f"[#FFB300]👎[/] “{q}”: noted" + (f" ({reason})" if reason else "")
                      + ". If you know the right query, [bold]/fix <sql>[/] teaches yoda the correct answer.")


def fix(s, sql: str, interaction_id: int | None = None) -> bool:
    """Save a corrected query for an answer. The SQL must pass the read-only guard and run."""
    store = _store(s)
    it = _target(store, interaction_id)
    try:
        res = s.query(sql)
    except GuardError as e:
        console.print(f"[red]✗ blocked:[/] {e}")
        return False
    except duckdb.Error as e:
        console.print(f"[red]✗ the corrected query failed:[/] {str(e).splitlines()[0]}")
        return False
    console.print(df_table(res.df, 10))
    store.add_feedback(it["id"], -1, reason=it.get("reason") or "corrected", corrected_sql=res.sql,
                       corrected_tables=s.tables_in(res.sql))
    s.refresh_usage()
    console.print(f"[green]✓[/] correction saved for “{it['question'][:70]}”. Similar questions will now use it.")
    return True


def show_stats(s) -> None:
    st = _store(s).stats()
    appr = f"{st['approval'] * 100:.0f}%" if st["approval"] is not None else "n/a"
    console.print(f"[bold #81C784]feedback[/]  {st['questions']} questions · {st['up']} 👍 · {st['down']} 👎 · "
                  f"approval {appr} · {st['corrections']} corrections")
    console.print(f"  example bank: {st['examples']} verified, {st['avoid']} to avoid · used {st['examples_used']} "
                  f"time(s) · training pairs: {st['pairs']} ({st['preference_pairs']} with a rejected answer)")
    if st["reasons"]:
        console.print("  👎 reasons: " + ", ".join(f"{r['reason']} {r['n']}" for r in st["reasons"]))


def show_suggestions(s) -> list[str]:
    from yoda.learn.behavior import suggestions

    items = suggestions(s, s.feedback)
    mark = {"frequent": "★", "verified": "✓", "starter": "·"}
    for i, it in enumerate(items, 1):
        console.print(f"  [bold #81C784]{i}[/] [dim]{mark[it['kind']]}[/] {it['text']}")
    if items:
        console.print("[dim]  type a number to ask it · ★ you ask this often · ✓ verified by you[/]")
    return [it["text"] for it in items]


@feedback_app.command("good")
def feedback_good(interaction: Annotated[Optional[int], typer.Option("--id", help="Answer id (default: last).")] = None):
    """👍 the last answer: its query becomes a verified example."""
    from yoda.cli import app as cli

    rate(cli._session(), 1, interaction_id=interaction)


@feedback_app.command("bad")
def feedback_bad(reason: Annotated[str, typer.Argument(help="wrong numbers | wrong table | wrong filter | …")] = "",
                 interaction: Annotated[Optional[int], typer.Option("--id")] = None):
    """👎 the last answer, optionally with a reason."""
    from yoda.cli import app as cli

    rate(cli._session(), -1, reason, interaction)


@feedback_app.command("fix")
def feedback_fix(sql: str, interaction: Annotated[Optional[int], typer.Option("--id")] = None):
    """Teach the correct query for the last answer (read-only SQL; it is run first to check it works)."""
    from yoda.cli import app as cli

    if not fix(cli._session(), sql, interaction):
        raise typer.Exit(1)


@feedback_app.command("list")
def feedback_list(n: Annotated[int, typer.Option("-n")] = 20):
    """Recent questions with their ratings."""
    from yoda.cli import app as cli

    store = _store(cli._session())
    t = Table(header_style="bold #81C784", border_style="#2E7D32")
    for c in ("id", "when", "question", "mode", "rating", "reason"):
        t.add_column(c, overflow="fold")
    for it in store.history(n):
        r = {1: "[green]👍[/]", -1: "[#FFB300]👎[/]"}.get(it.get("rating"), "")
        t.add_row(str(it["id"]), it["ts"][5:16].replace("T", " "), it["question"][:60], it["mode"] or "", r,
                  (it.get("reason") or "") + (" · corrected" if it.get("corrected_sql") else ""))
    console.print(t)


@feedback_app.command("stats")
def feedback_stats():
    """Approval rate, corrections and the size of the example bank."""
    from yoda.cli import app as cli

    show_stats(cli._session())


@feedback_app.command("examples")
def feedback_examples(delete: Annotated[Optional[int], typer.Option(help="Remove an example by id.")] = None,
                      avoid: Annotated[bool, typer.Option("--avoid", help="Show the 'avoid' list instead.")] = False):
    """The verified example bank yoda learns from."""
    from yoda.cli import app as cli

    store = _store(cli._session())
    if delete is not None:
        console.print("[green]✓[/] removed" if store.delete_example(delete) else "[yellow]no such example[/]")
        return
    t = Table(header_style="bold #81C784", border_style="#2E7D32", show_lines=True)
    for c in ("id", "question", "sql", "from", "used"):
        t.add_column(c, overflow="fold")
    for ex in store.examples("avoid" if avoid else "verified"):
        t.add_row(str(ex["id"]), ex["question"], ex["sql"][:300], ex.get("source") or "", str(ex.get("uses") or 0))
    console.print(t)


@feedback_app.command("export")
def feedback_export(out: Annotated[Optional[Path], typer.Option(help="Folder (default: .yoda/datasets).")] = None):
    """Write training data from feedback: sft.jsonl (question → SQL) and dpo.jsonl (chosen vs rejected)."""
    from yoda.cli import app as cli
    from yoda.learn.dataset import export

    s = cli._session()
    _store(s)
    r = export(s, out)
    console.print(f"[green]✓[/] {r['sft']} supervised pair(s) and {r['dpo']} preference pair(s) → {r['dir']}")
    console.print("[dim]Questions, schema and SQL only: no rows from your data. Stays on this machine.[/]")


@feedback_app.command("reset")
def feedback_reset(yes: Annotated[bool, typer.Option("--yes", "-y")] = False):
    """Forget behaviour signals and display preferences (ratings and examples are kept)."""
    from yoda.cli import app as cli

    store = _store(cli._session())
    if not yes and not typer.confirm("Forget what yoda learned from your behaviour (not your ratings)?"):
        raise typer.Exit()
    store.reset_personalisation()
    console.print("[green]✓[/] personalisation reset")
