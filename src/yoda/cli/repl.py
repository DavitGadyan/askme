"""Interactive REPL in the style of Claude Code: free-text questions + slash commands."""

from __future__ import annotations

import shlex
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from rich.table import Table
from rich.text import Text

from yoda.cli import banner
from yoda.cli.render import EventRenderer, console, df_table, sources_table, tables_table

COMMANDS: dict[str, str] = {
    "/help": "show this help",
    "/scan": "discover sources: /scan [paths…] [--network]",
    "/sources": "list sources",
    "/add": "add a source: /add <path | dsn>",
    "/connect": "enter credentials for a database: /connect <id>",
    "/ingest": "load data into the warehouse: /ingest [ids…] [--refresh]",
    "/tables": "list warehouse tables",
    "/describe": "describe a table: /describe <table>",
    "/sql": "run read-only SQL: /sql SELECT …",
    "/chart": "chart the last result: /chart [bar|line|pie]",
    "/export": "save the last result: /export file.csv|.xlsx|.md",
    "/report": "write a report: /report <topic>",
    "/model": "show or switch model: /model [id]",
    "/models": "model suggestions for this machine",
    "/fast": "switch mode: auto (quick path, agent as fallback) → fast → deep",
    "/memory": "show or add business facts: /memory [add <fact>]",
    "/good": "👍 the last answer (its query becomes a verified example)",
    "/bad": "👎 the last answer: /bad [wrong numbers | wrong table | wrong filter | wrong period]",
    "/fix": "teach the right query for the last answer: /fix SELECT …",
    "/suggest": "questions you ask often, plus ideas from your data",
    "/feedback": "feedback stats and the example bank",
    "/eval": "measure answer quality: /eval [demo|guardrails|feedback]",
    "/clear": "start a new conversation",
    "/doctor": "health report",
    "/demo": "create + load the sample dataset",
    "/exit": "quit",
}

STYLE = Style.from_dict({
    "prompt": "#43A047 bold",
    "bottom-toolbar": "#A5D6A7 bg:#1B5E20",
    "completion-menu.completion": "bg:#1B5E20 #E8F5E9",
    "completion-menu.completion.current": "bg:#43A047 #000000",
})


class SlashCompleter(Completer):
    def __init__(self, repl: "Repl"):
        self.repl = repl

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if not text.startswith("/"):
            return
        parts = text.split(" ")
        if len(parts) == 1:
            for cmd, desc in COMMANDS.items():
                if cmd.startswith(text):
                    yield Completion(cmd, start_position=-len(text), display_meta=desc)
        elif parts[0] in ("/describe",) and len(parts) == 2:
            for t in self.repl.table_names():
                if parts[1].lower() in t.lower():
                    yield Completion(t, start_position=-len(parts[1]))
        elif parts[0] in ("/model",) and len(parts) == 2:
            from yoda.models.catalog import load_catalog

            for m in load_catalog():
                if m.id.startswith(parts[1]):
                    yield Completion(m.id, start_position=-len(parts[1]))
        elif parts[0] in ("/connect", "/ingest") and len(parts) >= 2:
            for s in self.repl.session.catalog.sources():
                if str(s.id).startswith(parts[-1]) or s.name.startswith(parts[-1]):
                    yield Completion(str(s.id), start_position=-len(parts[-1]), display_meta=f"{s.name} ({s.status})")


class Repl:
    def __init__(self, state):
        from yoda.agent.session import Session

        self.state = state
        self.session = Session.open(state.workspace)
        self.session.ws.ensure()
        self.session._repl = True  # type: ignore[attr-defined]
        self.runner = None
        self.active = None
        self.mode_override: str | None = None
        self._tables_cache: list[str] | None = None
        self._suggested: list[str] = []
        self._rate_hint_shown = 0

    # -- helpers --------------------------------------------------------------------------------------------
    def table_names(self) -> list[str]:
        if self._tables_cache is None:
            self._tables_cache = [t["table_fqn"] for t in self.session.catalog.tables()]
        return self._tables_cache

    def refresh(self):
        self._tables_cache = None
        self.session.invalidate()
        if self.runner is not None:
            self.runner._agent = None  # rebuild with fresh table context

    def model_label(self) -> str:
        if self.active is None:
            from yoda.models.factory import resolve

            try:
                self.active = resolve(self.session.settings, self.state.model)
            except Exception as e:  # noqa: BLE001
                return f"unconfigured ({e})"
        return self.active.label

    def toolbar(self):
        mode = self.mode_override or (self.active.agent_mode if self.active else "?")
        n = len(self.table_names())
        ws = str(self.session.ws.root).replace(str(Path.home()), "~")
        return HTML(f" <b>model</b> {self.model_label()} · {mode} │ <b>ws</b> {ws} │ {n} tables │ /help ")

    def ensure_runner(self):
        if self.runner is None:
            from yoda.cli.app import make_runner

            self.runner, self.active = make_runner(self.session, self.mode_override)
            self.runner.source = "repl"
        return self.runner

    # -- main loop ------------------------------------------------------------------------------------------
    def run(self):
        if self.state.banner:
            banner.render(console, self.model_label(), str(self.session.ws.root).replace(str(Path.home()), "~"),
                          len(self.table_names()))
        if not self.table_names():
            console.print(Text("  No data yet. Try /demo for sample data, or /scan to find your files and DBs.",
                               style="#FFB300"))
        elif self.session.feedback is not None:
            from yoda.cli.learn_cmds import show_suggestions

            self._suggested = show_suggestions(self.session)
        kb = KeyBindings()

        @kb.add("escape", "enter")
        def _(event):
            event.current_buffer.insert_text("\n")

        ps = PromptSession(history=FileHistory(str(self.session.ws.history_path)), completer=SlashCompleter(self),
                           complete_while_typing=True, bottom_toolbar=self.toolbar, style=STYLE, key_bindings=kb)
        while True:
            try:
                line = ps.prompt(HTML("<prompt>yoda ❯ </prompt>"))
            except KeyboardInterrupt:
                continue
            except EOFError:
                break
            line = line.strip()
            while line.endswith("\\"):
                try:
                    line = line[:-1] + "\n" + ps.prompt("   … ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
            if not line:
                continue
            try:
                if line.startswith("/"):
                    if self.command(line) == "exit":
                        break
                elif line.isdigit() and 1 <= int(line) <= len(self._suggested):
                    picked = self._suggested[int(line) - 1]
                    if self.session.feedback is not None:
                        self.session.feedback.log_event("suggestion_click", text=picked)
                    console.print(f"[dim]❯ {picked}[/]")
                    self.ask(picked)
                else:
                    self.ask(line)
            except KeyboardInterrupt:
                console.print("[dim]cancelled[/]")
            except SystemExit:
                pass
            except Exception as e:  # noqa: BLE001 - keep the REPL alive
                console.print(f"[red]✗ {type(e).__name__}: {e}[/]")
        self.session.wh.close()
        console.print("[dim]May your data be with you. 👋[/]")

    def ask(self, question: str):
        if not self.table_names():
            console.print("[yellow]The warehouse is empty. Use /demo or /scan + /ingest first.[/]")
            return
        runner = self.ensure_runner()
        renderer = EventRenderer(console, self.state.verbose)
        with console.status("[green]thinking…", spinner="dots") as status:
            def ev(kind, data):
                status.stop()
                renderer(kind, data)
                if kind != "answer":
                    status.start()
            res = runner.ask(question, ev, mode=self.mode_override)
        if res.interaction_id and self._rate_hint_shown < 3:
            self._rate_hint_shown += 1
            console.print("[dim]  was this right?  /good  ·  /bad [reason]  ·  /fix <correct sql>[/]")

    def _event(self, kind: str, **payload):
        """Record what the user did with the last answer (a weak signal used for ranking only)."""
        store = self.session.feedback
        if store is not None:
            last = store.last_interaction()
            store.log_event(kind, last["id"] if last else None, **payload)

    def command(self, line: str):
        from yoda.cli import app as A

        try:
            parts = shlex.split(line)
        except ValueError:
            parts = line.split()
        cmd, args = parts[0].lower(), parts[1:]
        s = self.session
        if cmd in ("/exit", "/quit", "/q"):
            return "exit"
        if cmd == "/help":
            t = Table.grid(padding=(0, 2))
            t.add_column(style="bold #81C784")
            t.add_column(style="dim")
            for c, d in COMMANDS.items():
                t.add_row(c, d)
            console.print(t)
            console.print("[dim]Anything else is a question for yoda. Esc+Enter or trailing \\ for multi-line.[/]")
        elif cmd == "/scan":
            net = "--network" in args
            paths = [Path(a) for a in args if not a.startswith("--")] or None
            A.do_scan(paths, network=net, session=s)
            self.refresh()
        elif cmd == "/sources":
            console.print(sources_table(s.catalog.sources()))
        elif cmd == "/add" and args:
            A.do_add(args[0], session=s)
        elif cmd == "/connect" and args:
            A.do_connect(args[0], session=s)
        elif cmd == "/ingest":
            ids = [a for a in args if not a.startswith("--")] or None
            A.do_ingest(ids, refresh="--refresh" in args, describe="--describe" in args, session=s)
            self.refresh()
        elif cmd == "/tables":
            rows = s.catalog.tables()
            console.print(tables_table(rows) if rows else "[yellow]no tables yet[/]")
        elif cmd == "/describe" and args:
            A.show_describe(s, args[0])
        elif cmd == "/sql":
            query = line.split(None, 1)[1] if len(line.split(None, 1)) > 1 else ""
            if query:
                A.run_sql_cmd(s, query)
        elif cmd == "/chart":
            A.show_chart(s, args[0] if args else "bar")
            self._event("chart_open", kind=args[0] if args else "bar")
        elif cmd == "/export" and args:
            from yoda.reports.export import export

            if s.last_result is None:
                console.print("[yellow]no result yet[/]")
            else:
                console.print(f"[green]✓[/] saved {export(s.last_result.df, Path(args[0]))}")
                self._event("export")
        elif cmd == "/report" and args:
            runner = self.ensure_runner()
            runner.ask(f"Use the report-writer subagent to write a business report about: {' '.join(args)}. "
                       "Save it with save_report and tell me the path.", EventRenderer(console, self.state.verbose),
                       mode="deep")
        elif cmd == "/model":
            if args:
                A.models_use(args[0], runtime=None, base_url=None, pull=True)
                from yoda.config import load_settings

                s.settings = load_settings(s.ws)
                self.state.model = None
                self.runner = self.active = None
            console.print(f"model: [bold]{self.model_label()}[/]")
        elif cmd == "/models":
            A.models_suggest(show_all=False)
        elif cmd == "/fast":
            cur = self.mode_override or (self.active.agent_mode if self.active else "auto")
            self.mode_override = {"auto": "fast", "fast": "deep", "deep": "auto"}.get(cur, "auto")
            if self.runner:
                self.runner.mode = self.mode_override
            console.print(f"mode: [bold]{self.mode_override}[/]")
        elif cmd == "/memory":
            if args and args[0] == "add":
                A.memory("add", args[1:])
            else:
                A.memory("show", None)
            self.refresh()
        elif cmd == "/good":
            from yoda.cli import learn_cmds as L

            L.rate(s, 1)
        elif cmd == "/bad":
            from yoda.cli import learn_cmds as L

            L.rate(s, -1, " ".join(args))
        elif cmd == "/fix":
            from yoda.cli import learn_cmds as L

            query = line.split(None, 1)[1] if len(line.split(None, 1)) > 1 else ""
            if query:
                L.fix(s, query)
            else:
                console.print("[yellow]usage: /fix SELECT …  (the query that gives the right answer)[/]")
        elif cmd == "/suggest":
            from yoda.cli import learn_cmds as L

            self._suggested = L.show_suggestions(s)
        elif cmd == "/feedback":
            from yoda.cli import learn_cmds as L

            L.show_stats(s)
        elif cmd == "/eval":
            from yoda.cli.eval_cmds import eval_run

            eval_run(suite=args[0] if args else "demo", mode=self.mode_override, split="all", tag=None, case=None,
                     limit=None, label="", no_examples=False, collect=False, live=False, teach=False)
        elif cmd == "/clear":
            if self.runner:
                self.runner.new_thread()
            console.clear()
            console.print("[dim]new conversation[/]")
        elif cmd == "/doctor":
            A.doctor()
        elif cmd == "/demo":
            A.demo(out=Path("demo-data"), load=True)
            self.refresh()
        else:
            console.print(f"[yellow]unknown or incomplete command {cmd}; see /help[/]")
        return None


def run_repl(state) -> None:
    Repl(state).run()
