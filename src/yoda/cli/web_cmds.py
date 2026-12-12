"""`yoda web` and `yoda train …`."""

from __future__ import annotations

from typing import Annotated, Optional

import typer
from rich.prompt import Confirm
from rich.table import Table

from yoda.cli.render import console

train_app = typer.Typer(help="Fine-tune the local model on your feedback (NVIDIA GPU).")


def web(port: Annotated[Optional[int], typer.Option(help="Port on 127.0.0.1.")] = None,
        no_open: Annotated[bool, typer.Option("--no-open", help="Do not open the browser.")] = False):
    """Open the local web UI: ask questions, rate answers, see what yoda has learned."""
    import uvicorn

    from yoda.cli import app as cli
    from yoda.web.server import create_app

    s = cli._session()
    runner, active = cli.make_runner(s)
    port = port or s.settings.web.port
    app = create_app(s, runner, active.label)
    url = f"http://127.0.0.1:{port}/?t={app.state.token}"
    console.print(f"[green]✓[/] yoda web: [bold]{url}[/]")
    console.print("[dim]Only reachable from this computer. Ctrl-C to stop.[/]")
    if not no_open:
        import threading
        import webbrowser

        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


@train_app.command("status")
def train_status():
    """Is there enough feedback to fine-tune, and which adapters exist?"""
    from yoda.cli import app as cli
    from yoda.learn import train

    st = train.status(cli._session())
    console.print(f"training data: [bold]{st['examples']}[/] example(s), {st['preference_pairs']} preference pair(s) "
                  f"(fine-tuning is offered from {st['min_examples']})")
    console.print(f"training environment: {'[green]installed[/]' if st['installed'] else 'not installed (`yoda train setup`)'}"
                  + (f" · free GPU memory {st['gpu_free_gb']} GB" if st["gpu_free_gb"] is not None else " · no NVIDIA GPU"))
    if st["adapters"]:
        t = Table(header_style="bold #81C784", border_style="#2E7D32")
        for c in ("adapter", "base", "examples", "loss", "gate (tuned vs base)", "active"):
            t.add_column(c)
        for a in st["adapters"]:
            g = a.get("gate") or {}
            t.add_row(a["name"], a.get("base", ""), str(a.get("examples", "")),
                      f"{a.get('loss_start')} → {a.get('loss_end')}",
                      f"{g.get('tuned')}/{g.get('cases')} vs {g.get('base')}/{g.get('cases')} "
                      + ("[green]pass[/]" if g.get("passed") else "[red]fail[/]"), "★" if a["name"] == st["active"] else "")
        console.print(t)


@train_app.command("setup")
def train_setup(yes: Annotated[bool, typer.Option("--yes", "-y")] = False):
    """Install the training environment (PyTorch, transformers, peft: several GB) in ~/.yoda/runtimes/train."""
    from yoda.cli import app as cli
    from yoda.learn import train

    if train.is_installed():
        console.print(f"[green]✓[/] already installed at {train.venv_dir()}")
        return
    console.print(f"This creates {train.venv_dir()} and downloads about 6 GB of packages:")
    for cmd in train.install_commands():
        console.print(f"  [dim]$ {' '.join(cmd)}[/]")
    if not yes and not Confirm.ask("Install now?", default=False):
        raise typer.Exit()
    try:
        train.install(console)
    except Exception as e:  # noqa: BLE001
        cli._fail(f"install failed: {e}")
    console.print("[green]✓[/] training environment ready")


@train_app.command("run")
def train_run(base: Annotated[Optional[str], typer.Option(help="Hugging Face repo to train (default: the active "
                                                                "model's full-precision repo).")] = None,
              model: Annotated[Optional[str], typer.Option(help="Catalog id of the model to train, e.g. qwen2.5-0.5b.")] = None,
              epochs: Annotated[float, typer.Option()] = 3,
              force: Annotated[bool, typer.Option("--force", help="Train even with little data or memory.")] = False):
    """Train a LoRA adapter on your feedback, then score it against the base model on held-out questions."""
    from yoda.cli import app as cli
    from yoda.learn import train
    from yoda.models.catalog import get_model
    from yoda.models.factory import resolve

    s = cli._session()
    spec = get_model(model) if model else resolve(s.settings, cli.ST.model).spec
    try:
        r = train.run(s, spec, console, base=base, epochs=epochs, force=force)
    except RuntimeError as e:
        cli._fail(str(e))
    g = r["gate"]
    console.print(f"[green]✓[/] adapter [bold]{r['name']}[/]: loss {r['loss_start']} → {r['loss_end']} "
                  f"in {r['seconds']}s")
    verdict = "[green]passes[/]" if g["passed"] else "[red]fails[/]"
    console.print(f"  eval gate on {g['cases']} held-out question(s): tuned {g['tuned']} correct vs base {g['base']} "
                  f"→ {verdict}")
    if g["passed"]:
        console.print(f"  activate it with: [bold]yoda train use {r['name']}[/]")
    else:
        console.print("  [dim]Not activated: the adapter is not better than the base model on held-out questions.[/]")


@train_app.command("use")
def train_use(name: str, force: Annotated[bool, typer.Option("--force", help="Use it even if the gate failed.")] = False):
    """Serve the model with this adapter (vLLM only). The adapter must have passed its eval gate."""
    from yoda.cli import app as cli
    from yoda.config import save_setting
    from yoda.learn import train

    s = cli._session()
    a = train.find_adapter(name)
    if a is None:
        cli._fail("no such adapter; see `yoda train status`")
    if not (a.get("gate") or {}).get("passed") and not force:
        cli._fail("this adapter did not pass its eval gate, so it is not activated (use --force to override)")
    save_setting("learn.adapter", a["name"], ws=s.ws)
    console.print(f"[green]✓[/] adapter {a['name']} selected for this workspace")
    console.print("  It is loaded the next time yoda starts its own vLLM server: `yoda stop && yoda serve`.")
    console.print(f"  For a server you run yourself, add: [dim]{' '.join(train.serve_flags(a['path']))}[/]")


@train_app.command("rollback")
def train_rollback():
    """Go back to the base model."""
    from yoda.cli import app as cli
    from yoda.config import save_setting

    s = cli._session()
    save_setting("learn.adapter", None, ws=s.ws)
    console.print("[green]✓[/] using the base model again (restart the model server: `yoda stop && yoda serve`)")
