"""yoda CLI: Typer commands. Running `yoda` with no subcommand starts the REPL."""

from __future__ import annotations

import getpass
import os
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text

from yoda import __version__
from yoda.cli.render import EventRenderer, console, df_table, info_panel, sources_table, tables_table

app = typer.Typer(add_completion=False, no_args_is_help=False, rich_markup_mode="rich",
                  help="[bold green]yoda[/]: ask your business data, locally.")
models_app = typer.Typer(help="List, suggest, pull and switch local models.")
sources_app = typer.Typer(help="Manage data sources.")
config_app = typer.Typer(help="Inspect or change configuration.")
app.add_typer(models_app, name="models")
app.add_typer(sources_app, name="sources")
app.add_typer(config_app, name="config")

from yoda.cli.eval_cmds import eval_app  # noqa: E402
from yoda.cli.gateway_cmds import gateway_app  # noqa: E402
from yoda.cli.learn_cmds import feedback_app  # noqa: E402

app.add_typer(eval_app, name="eval")
app.add_typer(gateway_app, name="gateway")
app.add_typer(feedback_app, name="feedback")

from yoda.cli.web_cmds import train_app, web as _web  # noqa: E402

app.add_typer(train_app, name="train")
app.command("web")(_web)


class State:
    workspace: Path | None = None
    model: str | None = None
    banner: bool = True
    verbose: bool = False


ST = State()


def _session():
    from yoda.agent.session import Session

    s = Session.open(ST.workspace)
    s.ws.ensure()
    return s


def _fail(msg: str, code: int = 1):
    console.print(f"[red]✗[/] {msg}")
    raise typer.Exit(code)


def _version(value: bool):
    if value:
        console.print(f"yoda {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main_callback(
    ctx: typer.Context,
    workspace: Annotated[Optional[Path], typer.Option("--workspace", "-w", help="Workspace directory.")] = None,
    model: Annotated[Optional[str], typer.Option("--model", help="Model id override (see `yoda models list`).")] = None,
    no_banner: Annotated[bool, typer.Option("--no-banner", help="Hide the banner.")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show tool details.")] = False,
    version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True)] = False,
):
    ST.workspace = workspace
    ST.model = model
    ST.banner = not no_banner and os.environ.get("YODA_NO_BANNER") != "1"
    ST.verbose = verbose
    if ctx.invoked_subcommand is None:
        from yoda.cli.repl import run_repl

        run_repl(ST)


# ----------------------------------------------------------------------------------------------------- setup
@app.command()
def init():
    """Create the .yoda/ workspace folder here."""
    s = _session()
    console.print(f"[green]✓[/] workspace ready at [bold]{s.ws.dir}[/]")
    console.print("Next: [bold]yoda setup[/] → [bold]yoda scan[/] → [bold]yoda ingest[/] → [bold]yoda ask \"…\"[/]"
                  "   (or [bold]yoda demo[/] for sample data)")


@app.command()
def doctor():
    """Hardware, runtime, model and warehouse health report."""
    from yoda.hardware import detect
    from yoda.models.factory import resolve
    from yoda.models.selector import select

    s = _session()
    hw = detect()
    plan = select(hw)
    active = resolve(s.settings, ST.model)
    rt = active.runtime
    installed = rt.is_installed()
    if hasattr(rt, "adopt_existing"):
        rt.adopt_existing(active.spec)
    healthy = rt.healthy()
    has = rt.has_model(active.spec) if healthy or rt.name == "vllm" else False
    st = s.catalog.stats()
    ok, bad = "[green]✓[/]", "[red]✗[/]"
    rows = [
        ("hardware", hw.summary()),
        ("disk free", f"{hw.disk_free_gb:.0f} GB"),
        ("recommended", f"{plan.model.id} on {plan.runtime} ({plan.reason})"),
        ("active model", f"{active.label} · mode {active.agent_mode}"),
        ("runtime", f"{ok if installed else bad} installed   {ok if healthy else bad} running   "
                    f"{ok if has else bad} model available"),
        ("endpoint", rt.base_url),
        ("workspace", str(s.ws.root)),
        ("warehouse", f"{st['sources']} sources · {st['tables']} tables · {st['rows']:,} rows"),
    ]
    console.print(info_panel("yoda doctor", rows))
    if not installed or not has:
        console.print("[yellow]→ run [bold]yoda setup[/] to install the runtime and model.[/]")
    elif not healthy:
        console.print(f"[yellow]→ runtime not running; it starts automatically on first question "
                      f"(or run [bold]yoda serve[/]).[/]")
    console.print(Text("Privacy: yoda processes your data only on this computer. Questions, data and answers are "
                       "never sent anywhere. Model weights are downloaded once from Ollama / Hugging Face.",
                       style="dim"))


def _tool_probe(chat) -> bool:
    from langchain_core.tools import tool

    @tool
    def ping(x: int) -> str:
        """Ping with a number."""
        return str(x)

    try:
        msg = chat.bind_tools([ping]).invoke("Call the ping tool with x=1. Do not answer in text.")
        return any(tc["name"] == "ping" for tc in (msg.tool_calls or []))
    except Exception:
        return False


@app.command()
def setup(
    runtime: Annotated[str, typer.Option(help="auto | vllm | ollama")] = "auto",
    model: Annotated[Optional[str], typer.Option(help="Model id to install instead of the recommendation.")] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask for confirmation.")] = False,
):
    """Detect hardware, install the local runtime (vLLM on NVIDIA/Linux, else Ollama) and pull the model."""
    from yoda.config import save_setting
    from yoda.hardware import detect
    from yoda.models.catalog import get_model
    from yoda.models.factory import make_runtime
    from yoda.models.runtime.base import RuntimeError_
    from yoda.models.selector import select

    hw = detect()
    plan = select(hw)
    spec = get_model(model) if model else plan.model
    rt_name = plan.runtime if runtime == "auto" else runtime
    console.print(info_panel("setup plan", [
        ("hardware", hw.summary()),
        ("runtime", rt_name),
        ("model", f"{spec.id}  ({spec.hf if rt_name == 'vllm' else spec.ollama}, ~{spec.disk_gb} GB download)"),
        ("mode", spec.agent_mode),
        ("why", plan.reason),
    ]))
    if hw.disk_free_gb < spec.disk_gb * 2.5:
        console.print(f"[yellow]⚠ low disk space ({hw.disk_free_gb:.0f} GB free)[/]")
    if not yes and not Confirm.ask("Proceed?", default=True):
        raise typer.Exit()

    def run(rt_name: str):
        rt = make_runtime(rt_name)
        if rt_name == "vllm" and rt.adopt_existing(spec):
            console.print(f"[green]✓[/] found a running vLLM server at {rt.base_url} serving {spec.hf}; reusing it")
            return rt
        if not rt.is_installed():
            cmd = rt.install_command()
            shown = " ".join(cmd) if isinstance(cmd, list) else (cmd or "manual install")
            console.print(f"[bold]{rt_name}[/] is not installed. Install command:\n  [cyan]{shown}[/]")
            if not yes and not Confirm.ask(f"Install {rt_name} now?", default=True):
                raise typer.Exit(2)
            rt.install(console)
        if rt_name == "vllm":
            if not rt.has_model(spec):
                console.print(f"downloading {spec.hf} …")
                rt.pull(spec, console)
            console.print("starting vLLM server (first start compiles kernels, can take a few minutes)…")
            rt.start(spec, console)
        else:
            rt.start(spec, console)
            if not rt.has_model(spec):
                rt.pull(spec, console)
        return rt

    try:
        rt = run(rt_name)
    except RuntimeError_ as e:
        if rt_name == "vllm":
            console.print(f"[yellow]vLLM setup failed: {e}. Falling back to Ollama.[/]")
            rt_name = "ollama"
            try:
                rt = run(rt_name)
            except RuntimeError_ as e2:
                _fail(str(e2), 2)
        else:
            _fail(str(e), 2)

    console.print("checking tool calling …")
    chat = rt.chat_model(spec)
    mode = spec.agent_mode
    if mode in ("deep", "auto") and not _tool_probe(chat):
        console.print("[yellow]model did not pass the tool-calling probe; using fast mode[/]")
        mode = "fast"
    save_setting("model.id", spec.id)
    save_setting("model.runtime", rt_name)
    save_setting("model.agent_mode", mode)
    default_url = make_runtime(rt_name).default_url
    save_setting("model.base_url", rt.base_url if rt.base_url != default_url else None)
    served = getattr(rt, "served", None)
    save_setting("model.name", served if served and served != spec.id else None)
    console.print(f"[green]✓[/] ready: [bold]{spec.id}[/] on [bold]{rt_name}[/] ({mode} mode). "
                  f"Try [bold]yoda demo[/] or [bold]yoda scan[/].")


@app.command()
def serve():
    """Start the model runtime (vLLM server / Ollama daemon) and wait until it is ready."""
    from yoda.models.factory import resolve
    from yoda.models.runtime.base import RuntimeError_

    s = _session()
    active = resolve(s.settings, ST.model)
    try:
        active.runtime.start(active.spec, console)
    except RuntimeError_ as e:
        _fail(str(e), 2)
    console.print(f"[green]✓[/] {active.label} ready at {active.runtime.base_url}")


@app.command()
def stop():
    """Stop a vLLM server started by yoda."""
    from yoda.models.runtime.vllm import VLLMRuntime

    VLLMRuntime().stop()
    console.print("[green]✓[/] stopped")


# ---------------------------------------------------------------------------------------------------- models
@models_app.command("list")
def models_list():
    """Show the model catalog and what fits this machine."""
    models_suggest(show_all=True)


@models_app.command("suggest")
def models_suggest(show_all: Annotated[bool, typer.Option("--all", help="Include models that don't fit.")] = False):
    """Rank models that fit this machine, with speed estimates, and highlight lighter options."""
    from yoda.config import load_settings
    from yoda.hardware import detect
    from yoda.models.selector import suggest

    hw = detect()
    cur = load_settings().model.id
    console.print(Text(hw.summary(), style="dim"))
    t = Table(header_style="bold #81C784", border_style="#2E7D32")
    for c in ("model", "params", "fit", "device", "≈tok/s", "≈answer", "quality", "disk", "mode", ""):
        t.add_column(c, justify="right" if c in ("params", "≈tok/s", "≈answer", "disk") else "left",
                     no_wrap=c in ("model", ""), min_width=16 if c == "model" else None)
    sugg = suggest(hw)
    for s in sugg:
        if not show_all and s.fit == "too big":
            continue
        fit_style = {"fits": "green", "tight": "yellow", "too big": "red"}[s.fit]
        tag = {"recommended": "[bold green]★ recommended[/]", "lighter": "[cyan]⚡ faster[/]",
               "heavier": "[magenta]◆ best[/]"}.get(s.tag, "")
        if s.model.id == cur:
            tag += " [bold](active)[/]"
        if s.model.experimental:
            tag += " [dim]exp.[/]"
        t.add_row(s.model.id, f"{s.model.params_b:g}B", f"[{fit_style}]{s.fit}[/]", s.device, f"{s.tok_s:.0f}",
                  f"{s.est_answer_s:.0f}s", "★" * s.model.quality, f"{s.model.disk_gb:g} GB", s.model.agent_mode,
                  tag)
    console.print(t)
    rec = next((s for s in sugg if s.tag == "recommended"), None)
    light = next((s for s in sugg if s.tag == "lighter"), None)
    if rec and light:
        speed = rec.est_answer_s / max(light.est_answer_s, 0.1)
        console.print(f"[cyan]tip:[/] [bold]{light.model.id}[/] answers ~{speed:.1f}× faster than {rec.model.id} "
                      f"with lower accuracy on complex questions: [bold]yoda models use {light.model.id}[/]")
    if hw.ram_available_gb < hw.ram_gb * 0.5:
        console.print("[yellow]tip:[/] less than half of RAM is free; close apps or use a lighter model.")


@models_app.command("pull")
def models_pull(model_id: str, runtime: Annotated[Optional[str], typer.Option()] = None):
    """Download a model with the configured runtime."""
    from yoda.config import load_settings
    from yoda.hardware import detect
    from yoda.models.catalog import get_model
    from yoda.models.factory import make_runtime
    from yoda.models.selector import select

    spec = get_model(model_id)
    rt_name = runtime or load_settings().model.runtime or select(detect()).runtime
    rt = make_runtime(rt_name)
    if rt_name == "ollama":
        rt.start(spec, console)
    rt.pull(spec, console)


@models_app.command("use")
def models_use(model_id: str, runtime: Annotated[Optional[str], typer.Option(help="vllm|ollama|openai")] = None,
               base_url: Annotated[Optional[str], typer.Option(help="OpenAI-compatible endpoint")] = None,
               pull: Annotated[bool, typer.Option(help="Download if missing.")] = True):
    """Switch the active model (pulls it if needed)."""
    from yoda.config import load_settings, save_setting
    from yoda.hardware import detect
    from yoda.models.catalog import get_model
    from yoda.models.factory import make_runtime
    from yoda.models.selector import select

    spec = get_model(model_id)
    settings = load_settings()
    rt_name = runtime or settings.model.runtime or select(detect()).runtime
    if runtime:
        save_setting("model.runtime", runtime)
    if base_url:
        save_setting("model.base_url", base_url)
    rt = make_runtime(rt_name, base_url or settings.model.base_url)
    if pull and rt_name == "ollama":
        try:
            rt.start(spec, console)
            if not rt.has_model(spec):
                rt.pull(spec, console)
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]could not pull now ({e}); it will be pulled on first use[/]")
    save_setting("model.id", spec.id)
    save_setting("model.agent_mode", None)
    console.print(f"[green]✓[/] active model: [bold]{spec.id}[/] ({rt_name}, {spec.agent_mode} mode)")


# --------------------------------------------------------------------------------------------------- sources
@app.command()
def scan(
    paths: Annotated[Optional[list[Path]], typer.Argument(help="Folders/files to scan (default: home docs).")] = None,
    network: Annotated[bool, typer.Option("--network", help="Also probe the local subnet for DB servers.")] = False,
    subnet: Annotated[Optional[str], typer.Option(help="Private CIDR to probe, e.g. 192.168.1.0/24.")] = None,
    no_files: Annotated[bool, typer.Option("--no-files")] = False,
    no_db: Annotated[bool, typer.Option("--no-db")] = False,
    max_depth: Annotated[int, typer.Option()] = 6,
    yes: Annotated[bool, typer.Option("--yes", "-y")] = False,
):
    """Discover spreadsheets, files and databases (lists only, reads no data)."""
    do_scan(paths, network=network, subnet=subnet, files=not no_files, dbs=not no_db, max_depth=max_depth, yes=yes)


def do_scan(paths, *, network=False, subnet=None, files=True, dbs=True, max_depth=6, yes=False, session=None):
    from yoda.audit import audit
    from yoda.discovery import default_roots, discover
    from yoda.discovery.network import NetworkScopeError, local_subnets, validate_subnet

    s = session or _session()
    roots = [Path(p).expanduser().resolve() for p in paths] if paths else default_roots(s.ws.root)
    subnets = None
    if network:
        try:
            subnets = [validate_subnet(subnet)] if subnet else local_subnets()
        except (NetworkScopeError, ValueError) as e:
            _fail(str(e))
        if not subnets:
            console.print("[yellow]no private network interface found; skipping network scan[/]")
            network = False
        else:
            nets = ", ".join(str(n) for n in subnets)
            console.print(Text(
                f"Network scan: TCP-connect probe of common database ports on {nets}. No logins are attempted.\n"
                "Only scan networks you own or are authorized to scan.", style="yellow"))
            if not yes and not Confirm.ask("Run the network scan?", default=False):
                network = False
            else:
                audit(s.ws.audit_path, "network_scan", subnets=nets)
    console.print(Text("scanning: " + ", ".join(str(r) for r in roots), style="dim"))
    with console.status("[green]discovering sources…"):
        found = discover(roots, files=files, databases=dbs, network=network, max_depth=max_depth, subnets=subnets)
        new = 0
        for c in found:
            _, is_new = s.catalog.upsert_candidate(c)
            new += is_new
    audit(s.ws.audit_path, "scan", roots=[str(r) for r in roots], found=len(found), new=new)
    s.invalidate()
    srcs = s.catalog.sources()
    console.print(sources_table(srcs))
    console.print(f"[green]✓[/] {len(found)} found, {new} new.")
    pending = [x for x in srcs if x.status == "discovered"]
    if pending:
        console.print(f"[yellow]→ {len(pending)} database(s) need credentials: "
                      f"[bold]yoda connect <id>[/][/]")
    console.print("→ then [bold]yoda ingest[/] to load data.")
    return s


@sources_app.command("list")
def sources_list():
    """List known sources."""
    s = _session()
    console.print(sources_table(s.catalog.sources()))


@sources_app.command("show")
def sources_show(source: str):
    """Show a source and its tables."""
    s = _session()
    try:
        src = s.catalog.get(source)
    except KeyError as e:
        _fail(str(e))
    rows = [("name", src.name), ("kind", src.kind), ("location", src.location), ("origin", src.origin),
            ("status", src.status), ("last sync", str(src.last_sync or "never"))]
    if src.error:
        rows.append(("error", f"[red]{src.error}[/]"))
    if src.preview:
        rows.append(("preview", str(src.preview)[:300]))
    console.print(info_panel(f"source {src.id}", rows))
    tabs = s.catalog.tables(src.id)
    if tabs:
        console.print(tables_table(tabs))


@sources_app.command("add")
def sources_add(target: str, name: Annotated[Optional[str], typer.Option()] = None):
    """Add a source manually: a file/folder path or a DSN (postgresql://user:pw@host/db, mongodb://…)."""
    do_add(target, name)


def do_add(target: str, name: str | None = None, session=None):
    from yoda.connectors.credentials import set_secret
    from yoda.discovery import walk
    from yoda.discovery.envscan import kind_of, mask
    from yoda.discovery.models import Candidate

    s = session or _session()
    p = Path(target).expanduser()
    if p.exists():
        cands = list(walk([p.resolve()]))
        if not cands:
            _fail(f"no supported files found at {p}")
        for c in cands:
            src, new = s.catalog.upsert_candidate(c)
            console.print(f"[green]✓[/] {'added' if new else 'exists'}: [{src.id}] {src.name} ({src.kind})")
        return
    kind = kind_of(target)
    if not kind:
        _fail("not a path or a supported DSN (postgresql://, mysql://, mssql://, mongodb://, oracle://)")
    from urllib.parse import urlsplit

    u = urlsplit(target)
    opts = {"host": u.hostname, "port": u.port, "user": u.username,
            "database": u.path.lstrip("/").split("?")[0] or None}
    c = Candidate(kind=kind, location=mask(target), origin="manual", options={k: v for k, v in opts.items() if v})
    src, _ = s.catalog.upsert_candidate(c)
    if name:
        s.catalog.update_source(src.id, name=name)
        src = s.catalog.get(src.id)
    set_secret(src.name, target)
    _test_and_mark(s, src)


def _test_and_mark(s, src) -> bool:
    from yoda.store.sync import connector_for

    with console.status(f"testing connection to {src.location}…"):
        try:
            conn = connector_for(src)
            conn.test()
            conn.close()
        except Exception as e:  # noqa: BLE001
            s.catalog.update_source(src.id, status="error", error=str(e)[:300])
            console.print(f"[red]✗ connection failed:[/] {e}")
            return False
    s.catalog.update_source(src.id, status="connected", error=None)
    console.print(f"[green]✓[/] connected [{src.id}] {src.name}. Run [bold]yoda ingest {src.id}[/].")
    return True


@sources_app.command("remove")
def sources_remove(source: str, purge: Annotated[bool, typer.Option(help="Also drop ingested tables.")] = False):
    """Forget a source (and optionally its data)."""
    from yoda.connectors.credentials import delete_secret

    s = _session()
    try:
        src = s.catalog.get(source)
    except KeyError as e:
        _fail(str(e))
    s.catalog.remove_source(src.id, purge=purge)
    delete_secret(src.name)
    console.print(f"[green]✓[/] removed {src.name}{' and its tables' if purge else ''}")


@app.command()
def connect(source: str):
    """Enter credentials for a discovered database (stored in the OS keyring) and test the connection."""
    do_connect(source)


def do_connect(source: str, session=None):
    from yoda.connectors.credentials import get_secret, set_secret
    from yoda.connectors.sql import SqlConnector
    from yoda.discovery.envscan import scan_configs

    s = session or _session()
    try:
        src = s.catalog.get(source)
    except KeyError as e:
        _fail(str(e))
    if src.kind in ("csv", "excel", "parquet", "json", "sqlite"):
        console.print(f"{src.name} is a file; no credentials needed. Run [bold]yoda ingest {src.id}[/].")
        return
    if src.status == "unsupported":
        _fail(f"{src.kind} is detected but not supported for ingestion yet")
    console.print(f"Connecting [bold]{src.kind}[/] at [bold]{src.location}[/]")
    opts = dict(src.options)
    # connection string discovered in a config file?
    if src.origin == "envfile" and src.preview.get("found_in"):
        found = Path(src.preview["found_in"])
        dsn = next((c.secret for c in scan_configs([found.parent], max_depth=0) if c.location == src.location), None)
        if dsn and Confirm.ask(f"Use the connection string found in {found.name}?", default=True):
            set_secret(src.name, dsn)
            _test_and_mark(s, src)
            return
    host, port = opts.get("host"), opts.get("port")
    if not host and ":" in src.location:
        host, _, port = src.location.rpartition(":")
    opts["host"] = Prompt.ask("host", default=str(host or "127.0.0.1"))
    opts["port"] = int(Prompt.ask("port", default=str(port or "")) or 0) or None
    opts["user"] = Prompt.ask("username", default=opts.get("user") or ("postgres" if src.kind == "postgres" else
                                                                         "root" if src.kind == "mysql" else ""))
    pw = getpass.getpass("password (hidden, stored in OS keyring): ")
    if src.kind != "mongodb":
        db = Prompt.ask("database (blank = list them)", default=opts.get("database") or "")
        if not db:
            try:
                probe = SqlConnector(src.location, {**opts, "database": "postgres" if src.kind == "postgres" else ""},
                                     pw, kind=src.kind)
                dbs = probe.databases()
                probe.close()
                if dbs:
                    console.print("databases: " + ", ".join(dbs))
                    db = Prompt.ask("database", choices=dbs, default=dbs[0])
            except Exception as e:  # noqa: BLE001
                console.print(f"[yellow]could not list databases: {e}[/]")
                db = Prompt.ask("database")
        opts["database"] = db
    else:
        db = Prompt.ask("database (blank = all)", default=opts.get("database") or "")
        opts["database"] = db or None
    s.catalog.update_source(src.id, options={k: v for k, v in opts.items() if v is not None})
    if pw:
        set_secret(src.name, pw)
    elif get_secret(src.name) is None:
        set_secret(src.name, "")
    _test_and_mark(s, s.catalog.get(src.id))


# ---------------------------------------------------------------------------------------------------- ingest
@app.command()
def ingest(
    sources: Annotated[Optional[list[str]], typer.Argument(help="Source ids/names (default: all connected).")] = None,
    refresh: Annotated[bool, typer.Option("--refresh", help="Re-read sources that changed.")] = False,
    limit: Annotated[Optional[int], typer.Option(help="Max rows per table.")] = None,
    describe: Annotated[bool, typer.Option("--describe", help="Ask the LLM to describe each table.")] = False,
):
    """Load data from connected sources into the local warehouse."""
    do_ingest(sources, refresh=refresh, limit=limit, describe=describe)


def do_ingest(sources=None, *, refresh=False, limit=None, describe=False, session=None):
    from yoda.audit import audit
    from yoda.store.sync import ingest_source

    s = session or _session()
    srcs = [s.catalog.get(x) for x in sources] if sources else s.catalog.sources()
    srcs = [x for x in srcs if x.status not in ("discovered", "unsupported")]
    if not srcs:
        console.print("[yellow]nothing to ingest. Run [bold]yoda scan[/] (and [bold]yoda connect[/] for DBs).[/]")
        return
    describer = _describer(s) if describe else None
    total = 0
    for src in srcs:
        with console.status(f"[green]ingesting {src.name}…") as st:
            res = ingest_source(s.wh, s.catalog, src, refresh=refresh,
                                max_rows=limit or s.settings.ingest.max_rows,
                                chunk_rows=s.settings.ingest.chunk_rows,
                                progress=lambda m, st=st, n=src.name: st.update(f"[green]{n}: {m}"),
                                describe=describer)
        for fqn, n in res.tables:
            console.print(f"  [green]✓[/] {fqn} [dim]{n:,} rows[/]")
            total += 1
        if res.skipped and ST.verbose:
            console.print(f"  [dim]unchanged: {', '.join(res.skipped)}[/]")
        for e in res.errors:
            console.print(f"  [red]✗ {src.name}: {e}[/]")
        audit(s.ws.audit_path, "ingest", source=src.name, tables=len(res.tables), errors=len(res.errors))
    s.wh.close()
    s.invalidate()
    st = s.catalog.stats()
    console.print(f"[green]✓[/] {total} table(s) loaded · warehouse: {st['tables']} tables, {st['rows']:,} rows")


def _describer(s):
    from langchain_core.messages import HumanMessage

    from yoda.agent.prompts import DESCRIBE_TABLE_PROMPT
    from yoda.models.factory import chat_model, resolve

    try:
        from yoda.gateway.core import Gateway

        chat = chat_model(resolve(s.settings, ST.model), s.settings, console, gateway=Gateway.for_session(s))
    except Exception as e:  # noqa: BLE001
        console.print(f"[yellow]model unavailable for descriptions ({e}); using heuristics[/]")
        return None

    def describe(fqn: str, heuristic: str) -> str:
        from yoda.store.retrieval import compact_card

        cols = s.catalog.columns(fqn) if s.catalog.table(fqn) else []
        card = compact_card({"table_fqn": fqn, "row_count": 0, "description": heuristic}, cols) if cols else heuristic
        out = chat.invoke([HumanMessage(DESCRIBE_TABLE_PROMPT.format(card=card))]).content
        return f"{str(out).strip()} ({heuristic.split(':', 1)[0]})"

    return describe


# ----------------------------------------------------------------------------------------------------- query
@app.command()
def tables(source: Annotated[Optional[str], typer.Option()] = None):
    """List warehouse tables."""
    s = _session()
    sid = s.catalog.get(source).id if source else None
    rows = s.catalog.tables(sid)
    if not rows:
        console.print("[yellow]no tables yet: run [bold]yoda scan[/] then [bold]yoda ingest[/][/]")
        return
    console.print(tables_table(rows))


@app.command()
def describe(table: str):
    """Columns, types, stats and sample rows of a table."""
    show_describe(_session(), table)


def show_describe(s, table: str):
    fqn = s.catalog.resolve_table(table)
    if fqn is None:
        _fail(f"table {table!r} not found (see `yoda tables`)")
    t = s.catalog.table(fqn)
    console.print(f"[bold #26C6DA]{fqn}[/]  [dim]{t['row_count']:,} rows · original: {t['original_name']}[/]")
    console.print(Text(t["description"] or "", style="italic"))
    tab = Table(header_style="bold #81C784", border_style="#2E7D32")
    for c in ("column", "type", "semantic", "null %", "distinct", "min", "max", "examples"):
        tab.add_column(c, overflow="fold", max_width=30)
    for c in s.catalog.columns(fqn):
        ex = ", ".join(str(v["value"]) for v in c["top_values"][:4])
        tab.add_row(c["column_name"], c["data_type"], c["semantic_type"] or "", f"{c['null_pct']:.0f}",
                    str(c["distinct_count"]), str(c["min_value"] or "")[:20], str(c["max_value"] or "")[:20], ex)
    console.print(tab)
    from yoda.util import qident

    schema, name = fqn.split(".", 1)
    console.print(df_table(s.query(f"SELECT * FROM {qident(schema)}.{qident(name)} LIMIT 5").df, 5, title="sample"))


@app.command()
def sql(query: str, export: Annotated[Optional[Path], typer.Option(help="Save result (.csv/.xlsx/.md/…)")] = None):
    """Run a read-only SQL query on the warehouse."""
    run_sql_cmd(_session(), query, export)


def run_sql_cmd(s, query: str, export: Path | None = None):
    import duckdb

    from yoda.agent.guard import GuardError

    try:
        res = s.query(query)
    except GuardError as e:
        console.print(f"[red]✗ blocked:[/] {e}")
        if not getattr(s, "_repl", False):
            raise typer.Exit(3)
        return
    except duckdb.Error as e:
        console.print(f"[red]✗[/] {str(e).splitlines()[0]}")
        if not getattr(s, "_repl", False):
            raise typer.Exit(1)
        return
    console.print(df_table(res.df, 50))
    console.print(f"[dim]{res.total_rows:,} rows · {res.elapsed_s * 1000:.0f} ms[/]")
    if export:
        from yoda.reports.export import export as do_export

        console.print(f"[green]✓[/] saved {do_export(res.df, export)}")


def make_runner(s, mode: str | None = None):
    from yoda.agent.runner import Runner
    from yoda.models.factory import chat_model, resolve
    from yoda.models.runtime.base import RuntimeError_

    from yoda.gateway.core import Gateway

    active = resolve(s.settings, ST.model)
    gateway = Gateway.for_session(s)
    try:
        with console.status(f"[green]starting {active.label}…"):
            chat = chat_model(active, s.settings, None, gateway=gateway)
    except RuntimeError_ as e:
        _fail(f"{e}\n  Run `yoda setup` (or `yoda doctor`).", 2)
    runner = Runner(s, chat, mode or active.agent_mode, gateway=gateway)
    runner.model_label = active.label
    return runner, active


@app.command()
def ask(
    question: str,
    fast: Annotated[bool, typer.Option("--fast", help="Use the simple NL→SQL loop (good for tiny models).")] = False,
    deep: Annotated[bool, typer.Option("--deep", help="Use the tool-calling deep agent.")] = False,
    chart: Annotated[bool, typer.Option("--chart", help="Chart the last result.")] = False,
):
    """Answer one business question and exit."""
    s = _session()
    if not s.catalog.stats()["tables"]:
        _fail("the warehouse is empty: run `yoda scan` and `yoda ingest` (or `yoda demo`) first")
    runner, active = make_runner(s, "fast" if fast else "deep" if deep else None)
    console.print(Text(f"  {active.label} · {runner.mode} mode", style="dim"))
    renderer = EventRenderer(console, ST.verbose)
    with console.status("[green]thinking…", spinner="dots") as status:
        def ev(kind, data):
            status.stop()
            renderer(kind, data)
            if kind != "answer":
                status.start()
        runner.ask(question, ev)
    if chart:
        show_chart(s)


def show_chart(s, kind: str = "bar"):
    from yoda.reports.charts import chart_path, save_png, terminal_chart

    if s.last_result is None or s.last_result.df.empty:
        console.print("[yellow]no result to chart yet[/]")
        return
    df = s.last_result.df
    try:
        if len(df) > 12 and any("date" in str(t).lower() or "month" in c.lower() for c, t in df.dtypes.items()):
            kind = "line"
        console.print(Text.from_ansi(terminal_chart(df, kind, width=min(console.width - 4, 100))))
        path = save_png(df, chart_path(s.ws.reports_dir, "chart"), kind)
        console.print(f"[dim]saved {path}[/]")
    except ValueError as e:
        console.print(f"[yellow]{e}[/]")


@app.command()
def report(topic: str, out: Annotated[Optional[Path], typer.Option(help="Copy the report here.")] = None):
    """Write a multi-section markdown report with charts."""
    s = _session()
    runner, _ = make_runner(s, "deep")
    before = set(s.ws.reports_dir.glob("*.md"))
    prompt = (f"Use the report-writer subagent to write a business report about: {topic}. "
              "Save it with save_report and tell me the path.")
    with console.status("[green]writing report…"):
        runner.ask(prompt, EventRenderer(console, ST.verbose))
    new = sorted(set(s.ws.reports_dir.glob("*.md")) - before, key=lambda p: p.stat().st_mtime)
    if new and out:
        import shutil

        shutil.copy(new[-1], out)
        console.print(f"[green]✓[/] copied to {out}")


@app.command()
def memory(
    action: Annotated[str, typer.Argument(help="show | add | clear")] = "show",
    text: Annotated[Optional[list[str]], typer.Argument()] = None,
):
    """Business glossary and facts the agent remembers."""
    s = _session()
    mem = s.ws.memories_dir / "AGENTS.md"
    if action == "add" and text:
        fact = " ".join(text)
        s.catalog.add_fact(fact)
        with mem.open("a") as f:
            f.write(f"- {fact}\n")
        console.print(f"[green]✓[/] remembered: {fact}")
    elif action == "clear":
        s.catalog.clear_facts()
        mem.unlink(missing_ok=True)
        s.ws.ensure()
        console.print("[green]✓[/] memory cleared")
    else:
        facts = s.catalog.facts()
        console.print("\n".join(f"• {f}" for f in facts) if facts else "[dim]no facts yet: "
                      "yoda memory add \"fiscal year starts in April\"[/]")


@app.command()
def demo(out: Annotated[Path, typer.Option(help="Where to write the demo files.")] = Path("demo-data"),
         load: Annotated[bool, typer.Option(help="Also scan + ingest them.")] = True):
    """Create a sample small-business dataset (outdoor gear shop) to try yoda."""
    from yoda.cli.demo import generate

    s = _session()
    out = out if out.is_absolute() else s.ws.root / out
    files = generate(out)
    for f in files:
        console.print(f"[green]✓[/] {f}")
    if load:
        do_scan([out], files=True, dbs=False, session=s)
        do_ingest(session=s)
        console.print('Try: [bold]yoda ask "What were our top 5 products by revenue last quarter?"[/]')


# ----------------------------------------------------------------------------------------------------- config
@config_app.command("show")
def config_show():
    """Show effective configuration."""
    import json

    s = _session()
    console.print_json(json.dumps(s.settings.model_dump()))


@config_app.command("get")
def config_get(key: str):
    s = _session()
    section, _, field = key.partition(".")
    console.print(str(getattr(getattr(s.settings, section), field)))


@config_app.command("set")
def config_set(key: str, value: str,
               workspace_only: Annotated[bool, typer.Option("--workspace", help="Save in workspace config.")] = False):
    """Set a config value, e.g. `yoda config set model.runtime ollama`."""
    from yoda.config import save_setting

    s = _session()
    try:
        path = save_setting(key, None if value.lower() in ("none", "null", "") else value,
                            ws=s.ws if workspace_only else None)
    except ValueError as e:
        _fail(str(e))
    console.print(f"[green]✓[/] {key} = {value}  [dim]({path})[/]")


def main():
    try:
        app()
    except KeyboardInterrupt:
        console.print("\n[dim]interrupted[/]")
        sys.exit(130)
