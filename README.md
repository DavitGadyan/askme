# yoda: ask your business data, locally

**yoda** is a command-line data analyst for small and medium businesses. It runs on an ordinary laptop. It finds the company's spreadsheets and databases, loads them into one private local warehouse, and answers questions in plain language using a **local Qwen model**. No data leaves the machine.

```
yoda ❯ What were our top 5 products by revenue last quarter, and how did they trend by month?
  ⚙ search_schema(query="revenue product month")
  ⚙ run_sql
  ╭──────────────────────────────────────────────────────────────╮
  │ SELECT product, strftime(order_date, '%Y-%m') AS month, …    │
  ╰──────────────────────────────────────────────────────────────╯
╭─ yoda ─────────────────────────────────────────────────────────╮
│ Family Tent 4P led last quarter with $21,480 in revenue …      │
╰────────────────────────────────────────────────────────────────╯
```

## Features

- **Discovery** finds Excel/CSV/Parquet/JSON/SQLite files, local Postgres/MySQL/SQL Server/MongoDB servers, connection strings in `.env` files, and DB containers in Docker. Scanning the local subnet for DB servers is opt-in (`--network`).
- **Read-only by design.** Every query passes a SQL allow-list guard and runs on a read-only, sandboxed DuckDB connection. Source databases are opened in read-only sessions. Credentials live in the OS keyring.
- **One local warehouse.** Everything lands in DuckDB, with a profiled catalog: types, null %, ranges, top values and semantic types such as money, date and category.
- **Fits the hardware.** yoda picks the runtime and model automatically:

  | Machine | Runtime | Model |
  |---|---|---|
  | NVIDIA GPU ≥ 8 GB (Linux) | vLLM | Qwen2.5-7B-Instruct (AWQ) |
  | NVIDIA GPU (Windows) / Apple Silicon | Ollama | qwen2.5:7b |
  | CPU, ≥ 16 GB RAM | Ollama | qwen2.5:3b |
  | CPU, 8 GB RAM | Ollama | qwen2.5:1.5b (fast mode) |

  `yoda models suggest` shows lighter, faster options and the best-quality model that still fits.
- **Agent harness** built on **LangChain Deep Agents**: planning, `sql-analyst` and `report-writer` subagents, a business-glossary memory, and charts and reports. Small models get a **fast path** instead: a fixed NL→SQL→answer loop with automatic error repair.
- **Guardrails on every model call**: prompt-injection and "change the data" requests are refused, secrets and card numbers are masked, text inside your data is never treated as instructions, and figures no query supports are flagged. Also available as a local OpenAI-compatible proxy (`yoda gateway serve`).
- **Learns from you.** 👍 an answer and its query becomes a verified example for similar questions; 👎 and fix the SQL and yoda uses your correction from then on. With enough feedback, `yoda train` fine-tunes the local model on your GPU and only keeps the result if it scores at least as well as before.
- **Evals built in**: `yoda eval run` scores the model on a question set with known answers, so changes are measured.
- **Web UI** (`yoda web`): ask, chart, rate and correct answers in the browser, and see what yoda has learned.
- **A REPL in the style of Claude Code**, with slash commands, autocomplete, history, streaming tool calls and terminal charts.

## Install

```bash
# requires Python ≥ 3.11 and uv (https://docs.astral.sh/uv/)
uv tool install git+https://github.com/DavitGadyan/askme     # or, from a clone: uv tool install .
yoda setup        # detects hardware, installs vLLM or Ollama, downloads the right Qwen model
```

Optional drivers: `uv tool install ".[mssql,oracle]"`.

## Quickstart

```bash
mkdir acme && cd acme
yoda demo                       # sample shop data: sales.xlsx, customers.csv, inventory.sqlite, expenses.csv
yoda ask "Which region had the highest revenue in 2026?"
yoda                            # interactive REPL
```

With real data:

```bash
yoda scan                       # ~/Documents, ~/Desktop, ~/Downloads, this folder, localhost DBs, .env files
yoda scan ~/Shared/Finance --network   # also probe the office subnet (asks for consent)
yoda connect 5                  # enter credentials for a discovered database
yoda ingest                     # load everything into .yoda/warehouse.duckdb
yoda ask "Who are our top 10 customers by lifetime value?" --chart
yoda report "monthly sales and expenses overview"
```

## Commands

| Command | |
|---|---|
| `yoda` | interactive REPL (`/help` lists slash commands) |
| `yoda setup` · `doctor` · `serve` · `stop` | runtime and model management |
| `yoda models list\|suggest\|pull\|use` | model catalog and recommendations |
| `yoda scan [paths] [--network]` | discover sources |
| `yoda sources list\|show\|add\|remove` · `connect` | manage sources |
| `yoda ingest [--refresh] [--describe]` | load or refresh data |
| `yoda tables` · `describe T` · `sql "…"` | explore |
| `yoda ask "…" [--fast] [--chart]` · `report "…"` | analyse |
| `yoda web` | local web UI with 👍 / 👎, corrections and a Learning tab |
| `yoda feedback good\|bad\|fix\|examples\|export` | rate answers, manage the example bank, export training data |
| `yoda eval run [--suite demo\|guardrails\|feedback]` · `report` · `compare` | measure quality |
| `yoda gateway test\|log\|serve` | guardrails: try, inspect, run as a proxy |
| `yoda train setup\|status\|run\|use\|rollback` | fine-tune on your feedback (NVIDIA GPU) |
| `yoda memory add "fiscal year starts in April"` | teach business facts |
| `yoda config show\|get\|set` | configuration |

## Development

```bash
uv sync
uv run pytest                    # unit tests (offline, no model needed)
uv run pytest -m integration -o addopts=""   # live Postgres + MongoDB via Docker
```

The specifications are in [`specs/`](specs/): mission, tech, architecture, cli, discovery, data-store, models, agent, security and roadmap.

> **Naming note:** "yoda" is a working codename. Rename it before any public or commercial release (see `specs/roadmap.md`). The owl-sage mascot is an original design.
