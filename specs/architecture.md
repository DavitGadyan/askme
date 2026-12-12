# Architecture: yoda

## Layers

```
┌──────────────────────────────────────────────────────────────────────┐
│ CLI  (Typer commands · prompt_toolkit REPL · Rich rendering · banner)  │
└───────────────┬───────────────────────────────────────┬──────────────┘
                │ questions                              │ admin commands
┌───────────────▼──────────────┐            ┌────────────▼─────────────┐
│ Agent                         │            │ Setup / Models            │
│  • Deep agent (planning,      │            │  hardware → selector →    │
│    subagents, memory, HITL)   │◄──model────┤  runtime (vLLM | Ollama)  │
│  • Fast path (NL→SQL loop)    │            │  → BaseChatModel factory  │
└───────────────┬──────────────┘            └──────────────────────────┘
                │ tool calls
┌───────────────▼──────────────────────────────────────────────────────┐
│ Tools: list_tables · search_schema · describe_table · run_sql ·       │
│        profile_column · make_chart · save_report · remember_fact      │
│        (all SQL goes through the read-only guard)                     │
└───────────────┬──────────────────────────────────────────────────────┘
┌───────────────▼──────────────────────────────────────────────────────┐
│ Store: DuckDB warehouse (.yoda/warehouse.duckdb) + catalog (_yoda.*)  │
│        profiler · sync (incremental refresh)                          │
└───────────────┬──────────────────────────────────────────────────────┘
                │ ingest (snapshot) / attach (live)
┌───────────────▼──────────────────────────────────────────────────────┐
│ Connectors: files (xlsx/xls/csv/tsv/parquet/json) · sqlite ·          │
│             postgres · mysql · mssql · mongodb                        │
└───────────────▲──────────────────────────────────────────────────────┘
                │ candidate sources
┌───────────────┴──────────────────────────────────────────────────────┐
│ Discovery: filesystem walker · local DB probe · .env/config parser ·  │
│            docker inspector · opt-in subnet port probe               │
└──────────────────────────────────────────────────────────────────────┘
```

## Data flow

1. **`yoda scan`**: discovery writes candidates into `_yoda.sources` with `status='discovered'`.
2. **`yoda connect <id>`**: the user confirms the source and enters credentials, which go into the keyring. A test connection runs. The status becomes `connected`.
   File sources need no connect step: they are `connected` as soon as they are found.
3. **`yoda ingest`**: for every connected source, the connector lists its datasets (sheets or tables or collections), reads them (with a row cap) and writes them into the warehouse schema `src_<source_slug>`. The profiler then fills `_yoda.tables` and `_yoda.columns`.
4. **`yoda ask`** (or REPL input): the agent uses `search_schema` (BM25 over the catalog) to find the relevant tables and `describe_table` for their columns. It writes SQL and runs it through the guard with `run_sql`, then explains the result and can chart it or save a report.

## Workspace layout

```
<workspace>/.yoda/
  config.toml          workspace overrides
  warehouse.duckdb     all data + catalog (_yoda schema)
  agent/               deep-agent filesystem root (virtual_mode)
    memories/AGENTS.md business glossary & learned facts
    reports/           markdown reports + PNG charts
  history              REPL history
  audit.log            every SQL statement executed, with timestamp
~/.yoda/
  config.toml          global config: selected model, runtime endpoint
  runtimes/vllm/       isolated venv for vLLM (GPU path)
  logs/                runtime logs
```

## Package layout

```
src/yoda/
  __init__.py, __main__.py
  config.py            Settings (pydantic), load/save TOML, workspace resolution
  hardware.py          HardwareProfile detection
  audit.py             append-only audit log
  cli/                 app.py, repl.py, banner.py, render.py, demo.py, eval_cmds.py, gateway_cmds.py,
                       learn_cmds.py, web_cmds.py
  models/              catalog.yaml, catalog.py, selector.py, factory.py, runtime/{base,ollama,vllm}.py
  discovery/           files.py, local_db.py, network.py, fingerprint.py, envscan.py, docker.py, models.py
  connectors/          base.py, files.py, sqlite.py, sql.py (pg/mysql/mssql via SQLAlchemy), mongodb.py, registry.py
  store/               warehouse.py, catalog.py, profiler.py, sync.py, retrieval.py
  agent/               guard.py, tools.py, prompts.py, hints.py, subagents.py, builder.py, fastpath.py,
                       runner.py, session.py
  gateway/             checks.py (guardrail checks), core.py (Gateway: config, rate limit, trace),
                       model.py (GuardedChatModel), server.py (OpenAI-compatible proxy)
  learn/               store.py (feedback.sqlite), examples.py (example bank), behavior.py (signals),
                       dataset.py (training export), train.py + train_script.py (LoRA fine-tuning)
  evals/               cases/*.yaml, score.py, runner.py, guardrails.py
  web/                 server.py (FastAPI), static/index.html
  reports/             charts.py, export.py

A question travels: CLI/REPL/web → `Runner.ask` → gateway input checks → example bank lookup → fast path or deep
agent (every model call wrapped by `GuardedChatModel`) → `Session.query` (SQL guard, read-only DuckDB) → gateway
output checks → the answer is logged to the feedback store, where 👍/👎 and behaviour events attach to it.
```

## Key interfaces

```python
class Connector(Protocol):
    kind: str
    def test(self) -> None: ...                     # raises on failure
    def list_datasets(self) -> list[DatasetRef]: ...
    def read(self, ref: DatasetRef, limit: int | None) -> Iterator[pd.DataFrame]: ...  # chunks

class Runtime(Protocol):
    name: str
    def is_installed(self) -> bool: ...
    def install(self, console) -> None: ...
    def ensure_model(self, model: ModelSpec, console) -> None: ...
    def start(self, model: ModelSpec) -> None: ...  # no-op for ollama daemon
    def healthy(self) -> bool: ...
    def chat_model(self, model: ModelSpec, **kw) -> BaseChatModel: ...
```

## Concurrency and performance

- Discovery: the filesystem walk uses `os.scandir`; the port probe uses `asyncio.open_connection`, at most 256 at once with a 0.5 s timeout.
- Ingestion streams chunks of 50k rows, which keeps memory bounded on 8 GB laptops.
- Agent tool outputs are truncated (40 rows / 4k chars by default) so they fit small context windows.
