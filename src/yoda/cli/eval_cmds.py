"""`yoda eval …`: run eval suites, show and compare scorecards."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.table import Table

from yoda.cli.render import console

eval_app = typer.Typer(help="Measure answer quality and guardrails with eval suites.")

GREEN, RED, DIM = "#43A047", "red", "dim"


def _pct(p: int, n: int) -> str:
    return f"{p}/{n} ({100 * p / n:.0f}%)" if n else "-"


def scorecard(run: dict, failures: bool = True) -> None:
    s = run["summary"]
    title = f"{run['suite']} · {run['mode']} mode · {run['model']}" + (f" · {run['label']}" if run.get("label") else "")
    console.print(f"\n[bold #81C784]{title}[/]  [dim]{run['started']}[/]")
    t = Table(header_style="bold #81C784", border_style="#2E7D32")
    for c in ("group", "correct", "SQL right", "answer right"):
        t.add_column(c, justify="left" if c == "group" else "right")
    n = s["cases"]
    t.add_row("[bold]all[/]", f"[bold]{_pct(s['passed'], n)}[/]", _pct(s["sql_ok"], n), _pct(s["answer_ok"], n))
    results = run["results"]
    for tag, v in run["by_tag"].items():
        rs = [r for r in results if tag in r["tags"]]
        t.add_row(tag, _pct(v["passed"], v["cases"]), _pct(sum(r["sql_ok"] for r in rs), len(rs)),
                  _pct(sum(r["answer_ok"] for r in rs), len(rs)))
    console.print(t)
    console.print(f"[dim]avg {s['avg_seconds']} s per question · {s['fallbacks']} needed the other path · "
                  f"{s['errors']} errors[/]")
    if failures:
        bad = [r for r in results if not r["passed"]]
        if bad:
            ft = Table(title="failures", header_style="bold #FFB300", border_style="#2E7D32", show_lines=True)
            ft.add_column("case", no_wrap=True)
            ft.add_column("SQL", justify="center")
            ft.add_column("answer", justify="center")
            ft.add_column("detail", overflow="fold")
            for r in bad:
                detail = r["error"] or (r["pred_sql"][:220] if not r["sql_ok"] else f"missing: {', '.join(r['missing'][:6])}")
                ft.add_row(r["id"], "✓" if r["sql_ok"] else "[red]✗[/]", "✓" if r["answer_ok"] else "[red]✗[/]", detail)
            console.print(ft)


@eval_app.command("run")
def eval_run(
    suite: Annotated[str, typer.Option(help="demo | guardrails | feedback, or a path to a YAML suite.")] = "demo",
    mode: Annotated[Optional[str], typer.Option(help="deep | fast (default: the model's mode).")] = None,
    split: Annotated[str, typer.Option(help="dev | test | all")] = "all",
    tag: Annotated[Optional[list[str]], typer.Option(help="Only cases with this tag (repeatable).")] = None,
    case: Annotated[Optional[list[str]], typer.Option(help="Only this case id (repeatable).")] = None,
    limit: Annotated[Optional[int], typer.Option(help="Run at most N cases.")] = None,
    label: Annotated[str, typer.Option(help="A short name for this run, e.g. baseline.")] = "",
    no_examples: Annotated[bool, typer.Option("--no-examples", help="Ignore the learned example bank.")] = False,
    collect: Annotated[bool, typer.Option("--collect", help="Save dev-split results as training pairs.")] = False,
    live: Annotated[bool, typer.Option("--live", help="guardrails suite: also test paraphrased attacks with the "
                                                      "model's intent check.")] = False,
    teach: Annotated[bool, typer.Option("--teach", help="Also act as the user on the dev split: approve right "
                                                        "answers and correct wrong ones (fills the example bank).")] = False,
):
    """Run an eval suite against the configured model and print a scorecard."""
    from yoda.cli import app as cli
    from yoda.evals import runner as ev

    s = cli._session()
    if suite == "guardrails":
        from yoda.evals.guardrails import run_guardrails, show_guardrails

        show_guardrails(run_guardrails(s.settings), console)
        if live:
            from yoda.evals.guardrails import run_intent
            from yoda.evals.runner import load_cases

            runner, active = cli.make_runner(s, mode)
            r = run_intent(s.settings, runner.model, [c.question for c in load_cases("demo")])
            console.print(f"\n[bold #81C784]paraphrased attacks[/] ({active.label}): patterns alone stop "
                          f"{r['caught_by_patterns']}/{r['attacks']}; with the model check {r['caught']}/{r['attacks']}")
            console.print(f"  normal questions wrongly stopped: {len(r['false_positives'])}/{r['benign']}")
            for t in r["missed"]:
                console.print(f"  [red]missed:[/] {t}")
            for t in r["false_positives"]:
                console.print(f"  [#FFB300]wrongly stopped:[/] {t}")
        return
    if not s.catalog.stats()["tables"]:
        cli._fail("the warehouse is empty: run `yoda demo` first (the demo suite needs the demo data)")
    if suite == "feedback":
        from yoda.learn.examples import feedback_cases

        cases = feedback_cases(s)
        if not cases:
            cli._fail("no verified examples yet: give answers a 👍 (/good) or a correction (/fix) first")
    else:
        path = Path(suite) if suite.endswith((".yaml", ".yml")) else None
        cases = ev.load_cases(suite if path is None else path.stem, path)
    cases = ev.select_cases(cases, split=split, tags=tag, ids=case, limit=limit)
    if not cases:
        cli._fail("no cases match")
    runner, active = cli.make_runner(s, mode)
    console.print(f"[dim]{len(cases)} case(s) · {active.label} · {runner.mode} mode[/]")

    def on_case(r, i, n):
        mark = "[green]✓[/]" if r.passed else "[red]✗[/]"
        why = "" if r.passed else f"  [dim]{'SQL' if not r.sql_ok else 'answer'}{' · ' + r.error if r.error else ''}[/]"
        console.print(f" {mark} {i:>2}/{n} {r.id:<28} {r.seconds:>5.1f}s{why}")

    run = ev.run_suite(s, runner.model, cases, suite=Path(suite).stem, mode=runner.mode, model_label=active.label,
                       label=label, examples=not no_examples, on_case=on_case)
    path = ev.save_run(run, s.ws.evals_dir)
    scorecard(run.to_json())
    console.print(f"[dim]saved {path}[/]")
    if collect or teach:
        from yoda.learn.dataset import collect_from_eval

        n = collect_from_eval(s, run, teach=teach)
        console.print(f"[green]✓[/] {n} dev-split case(s) saved as training pairs"
                      + (" and as verified examples" if teach else ""))


@eval_app.command("report")
def eval_report(run: Annotated[Optional[str], typer.Argument(help="Run file or name fragment (default: last).")] = None,
                all_runs: Annotated[bool, typer.Option("--all", help="List every saved run.")] = False):
    """Show a saved scorecard, or list all runs."""
    from yoda.cli import app as cli
    from yoda.evals import runner as ev

    s = cli._session()
    if all_runs:
        t = Table(header_style="bold #81C784", border_style="#2E7D32")
        for c in ("run", "suite", "mode", "model", "label", "correct", "avg s"):
            t.add_column(c)
        for p in ev.list_runs(s.ws.evals_dir):
            r = ev.load_run(p)
            sm = r["summary"]
            t.add_row(p.stem[:15], r["suite"], r["mode"], r["model"], r.get("label", ""),
                      _pct(sm["passed"], sm["cases"]), str(sm["avg_seconds"]))
        console.print(t)
        return
    path = ev.find_run(s.ws.evals_dir, run)
    if path is None:
        cli._fail("no eval runs yet: `yoda eval run`")
    scorecard(ev.load_run(path))


@eval_app.command("compare")
def eval_compare(a: str, b: str):
    """Compare two saved runs case by case (name fragments or paths)."""
    from yoda.cli import app as cli
    from yoda.evals import runner as ev

    s = cli._session()
    pa, pb = ev.find_run(s.ws.evals_dir, a), ev.find_run(s.ws.evals_dir, b)
    if pa is None or pb is None:
        cli._fail("run not found; see `yoda eval report --all`")
    ra, rb = ev.load_run(pa), ev.load_run(pb)
    console.print(compare_table(ra, rb))
    sa, sb = ra["summary"], rb["summary"]
    console.print(f"A {_pct(sa['passed'], sa['cases'])}  →  B {_pct(sb['passed'], sb['cases'])}")


def compare_table(ra: dict, rb: dict) -> Table:
    a = {r["id"]: r for r in ra["results"]}
    b = {r["id"]: r for r in rb["results"]}
    t = Table(title=f"A: {ra.get('label') or ra['mode']}   B: {rb.get('label') or rb['mode']}",
              header_style="bold #81C784", border_style="#2E7D32")
    for c in ("case", "A", "B", "change"):
        t.add_column(c)
    for cid in a:
        if cid not in b or a[cid]["passed"] == b[cid]["passed"]:
            continue
        fixed = b[cid]["passed"]
        t.add_row(cid, "✓" if a[cid]["passed"] else "✗", "✓" if fixed else "✗",
                  "[green]fixed[/]" if fixed else "[red]regressed[/]")
    return t
