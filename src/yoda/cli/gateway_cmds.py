"""`yoda gateway …`: test the guardrails, read their log, or run them as a local OpenAI-compatible proxy."""

from __future__ import annotations

from typing import Annotated, Optional

import typer
from rich.table import Table

from yoda.cli.render import console

gateway_app = typer.Typer(help="Guardrails gateway: test, log, and local proxy.")

STYLE = {"allow": "green", "warn": "#FFB300", "mask": "#26C6DA", "block": "red"}


@gateway_app.command("test")
def gateway_test(text: str,
                 stage: Annotated[str, typer.Option(help="input | data | output")] = "input"):
    """Show what the guardrails do with a piece of text (nothing is sent to a model)."""
    from yoda.cli import app as cli
    from yoda.gateway.core import Gateway

    s = cli._session()
    gw = Gateway(s.settings.gateway.model_copy(update={"log": False, "rate_per_min": 0}))
    if stage == "data":
        clean = gw.sanitize_data(text)
        action, rules, out, msg = ("mask" if clean != text else "allow"), [], clean, ""
    else:
        v = gw.check_input(text) if stage == "input" else gw.check_output(text, [])
        action, rules, out, msg = v.action, v.rules, v.text, v.message
    console.print(f"[{STYLE[action]}]{action}[/]" + (f"  [dim]{', '.join(rules)}[/]" if rules else ""))
    if msg:
        console.print(msg)
    elif out != text:
        console.print(out)


@gateway_app.command("log")
def gateway_log(n: Annotated[int, typer.Option("-n", help="How many entries.")] = 30,
                all_calls: Annotated[bool, typer.Option("--all", help="Include plain model calls.")] = False):
    """Recent guardrail decisions for this workspace."""
    from yoda.cli import app as cli
    from yoda.gateway.core import Gateway

    s = cli._session()
    gw = Gateway.for_session(s)
    recs = [r for r in gw.tail(2000) if all_calls or r.get("stage") != "model"][-n:]
    st = gw.stats()
    console.print(f"[dim]{st['model_calls']} model calls · avg {st['avg_ms']} ms · "
                  + (" · ".join(f"{k} {v}" for k, v in st["by_rule"].items()) or "no guardrail events") + "[/]")
    if not recs:
        return
    t = Table(header_style="bold #81C784", border_style="#2E7D32")
    for c in ("time", "stage", "action", "rules", "detail"):
        t.add_column(c, overflow="fold")
    for r in recs:
        a = r.get("action", "")
        t.add_row(r["ts"][11:19], r.get("stage", ""), f"[{STYLE.get(a, 'dim')}]{a}[/]" if a else f"{r.get('ms', '')} ms",
                  ", ".join(r.get("rules", [])), str(r.get("detail") or r.get("excerpt") or "")[:70])
    console.print(t)


@gateway_app.command("serve")
def gateway_serve(port: Annotated[Optional[int], typer.Option(help="Port on 127.0.0.1.")] = None,
                  upstream: Annotated[Optional[str], typer.Option(help="Model server base URL (default: the "
                                                                       "configured runtime).")] = None):
    """Run an OpenAI-compatible proxy on 127.0.0.1 that applies the guardrails to any local tool."""
    import uvicorn

    from yoda.cli import app as cli
    from yoda.gateway.core import Gateway
    from yoda.gateway.server import create_app
    from yoda.models.factory import resolve
    from yoda.models.runtime.base import RuntimeError_

    s = cli._session()
    if upstream is None:
        active = resolve(s.settings, cli.ST.model)
        try:
            active.runtime.start(active.spec, None)
        except RuntimeError_ as e:
            cli._fail(f"{e}\n  Run `yoda setup` first, or pass --upstream.", 2)
        upstream = active.runtime.openai_base_url()
    port = port or s.settings.gateway.port
    console.print(f"[green]✓[/] gateway on [bold]http://127.0.0.1:{port}/v1[/] → {upstream}")
    console.print("[dim]Point OpenAI-compatible tools at that URL. Ctrl-C to stop.[/]")
    uvicorn.run(create_app(upstream, Gateway.for_session(s)), host="127.0.0.1", port=port, log_level="warning")
