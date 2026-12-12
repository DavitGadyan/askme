# Tech stack: yoda

## Language and packaging

| Choice | Why |
|---|---|
| **Python 3.11+** (developed on 3.12) | It has the best data ecosystem (pandas, DuckDB, DB drivers), and LangChain Deep Agents is Python-first |
| **uv** | Fast, reproducible installs. `uv tool install yoda-harness` gives a single `yoda` binary on PATH. It is also used to create an isolated venv for the vLLM runtime |
| `src/` layout, `pyproject.toml` (hatchling) | Standard; the entry point is `yoda = yoda.cli.app:main` |

## Agent harness

| Choice | Why |
|---|---|
| **LangChain Deep Agents** (`deepagents` ≥ 0.7) | Planning (todo middleware), subagents (`task` tool), a virtual filesystem for scratch work and reports, human-in-the-loop interrupts and long-term memory files, all on top of LangGraph |
| **LangGraph** checkpointer (`MemorySaver`, or SQLite when available) | Conversation threads in the REPL that can be resumed |
| **langchain-ollama** (`ChatOllama`) | Talks to the Ollama runtime on CPU-only or non-Linux machines |
| **langchain-openai** (`ChatOpenAI(base_url=…)`) | Talks to the vLLM OpenAI-compatible server on NVIDIA GPUs, or to any OpenAI-compatible local server (LM Studio, llama.cpp server) |
| Custom **fast path** (plain LangChain calls) | Tiny models (< 3B) cannot reliably drive a multi-tool agent. A fixed NL→SQL→answer loop with retries works better for them |

## Model runtimes

| Hardware | Runtime | Default model |
|---|---|---|
| NVIDIA GPU, ≥ 8 GB VRAM, Linux | **vLLM** in its own venv (`~/.yoda/runtimes/vllm`) | `Qwen/Qwen2.5-7B-Instruct-AWQ` (about 5.5 GB VRAM for weights) |
| NVIDIA GPU, but vLLM unavailable (Windows/macOS, or install failed) | **Ollama** (it uses CUDA itself) | `qwen2.5:7b` |
| Apple Silicon | Ollama (Metal) | `qwen2.5:7b` if RAM ≥ 16 GB, otherwise `qwen2.5:3b` |
| CPU only | **Ollama** | chosen by RAM: `qwen2.5:3b` / `qwen2.5:1.5b` / `qwen2.5:0.5b` |

All Qwen 2.5 Instruct sizes support tool calling (Hermes format), which Deep Agents needs. The model catalog lives in `src/yoda/models/catalog.yaml`, so newer Qwen generations can be added without code changes.

## Data layer

| Choice | Why |
|---|---|
| **DuckDB** | An embedded, columnar, fast analytical SQL engine. A single file holds the store. It reads CSV/Parquet/JSON natively and can ATTACH Postgres/MySQL/SQLite live |
| **pandas + openpyxl + xlrd** | Reliable Excel parsing (multiple sheets, header detection, merged cells) |
| **pyarrow** | Fast pandas → DuckDB transfer, and Parquet support |
| **SQLAlchemy 2** + drivers: `psycopg` (Postgres), `pymysql` (MySQL/MariaDB), `pymssql` (MSSQL, optional extra), `oracledb` (Oracle, optional extra) | One way to reflect schemas and stream rows from any SQL database |
| **pymongo** | MongoDB sampling and export |
| **sqlglot** | Parses SQL for the read-only guard and transpiles between dialects |
| **rank-bm25** | Lightweight schema retrieval: picks the relevant tables so prompts stay small for small models. No embedding model needed |

## CLI and UX

| Choice | Why |
|---|---|
| **Typer** | Subcommands with typed options and automatic `--help` |
| **Rich** | Tables, panels, markdown, spinners, syntax-highlighted SQL, and the pixel-art banner using half-block characters |
| **prompt_toolkit** | REPL with history, slash-command autocompletion, multiline input and a bottom status toolbar |
| **plotext** | Charts drawn directly in the terminal |
| **matplotlib** (Agg) | PNG charts saved alongside reports |

## System and security

| Choice | Why |
|---|---|
| **psutil** | CPU, RAM and disk detection |
| **nvidia-ml-py** (`pynvml`), with an `nvidia-smi` fallback | GPU name and VRAM |
| **keyring** | Keeps DB credentials in the OS keychain (Secret Service / Keychain / Windows Credential Locker). A file fallback with 0600 permissions is used when no keyring backend exists |
| **pydantic / pydantic-settings** | Typed config; files plus `YODA_*` environment overrides |
| **httpx** | Runtime health checks and the Ollama REST API |
| **PyYAML / tomllib / tomli-w** | Model catalog and config files |

## Gateway, learning and web

- **FastAPI + uvicorn** serve the web UI and the gateway proxy. Both bind to 127.0.0.1. The page is one static
  HTML file with no build step and no CDN, so it works offline and adds no Node toolchain.
- **SQLite** (standard library) holds feedback, separate from the DuckDB warehouse, so the web server and the REPL
  can write at the same time while the warehouse stays read-only for queries.
- **Guardrails are built in**, not a third-party service or hub: regular expressions and checksums for the fast
  layer, the local model itself for intent classification.
- **Fine-tuning** uses PyTorch, transformers, peft and bitsandbytes in a separate venv
  (`~/.yoda/runtimes/train`), installed only by `yoda train setup`. The training loop is a short custom script
  (cross-entropy plus a DPO term), which avoids depending on a trainer library's changing API.

## Testing

- **pytest**. Tests do not depend on a live LLM: a fake tool-calling chat model drives both the agent loop and the fast path.
- **mongomock**, for Mongo connector tests without a server.
- Optional Docker-based integration tests (`-m integration`) that run real Postgres and Mongo.

## Version policy

- Pin lower bounds only: `deepagents>=0.7`, `langchain-core>=1.0`, `duckdb>=1.1`.
- `uv.lock` is committed for reproducible dev installs.
