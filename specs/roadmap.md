# Roadmap

## v0.1: Foundation (this build)

- [x] Specs (`specs/*.md`)
- [x] Hardware detection + model catalog + selector + `models suggest`
- [x] Runtimes: vLLM (NVIDIA/Linux), Ollama (CPU/macOS/Windows), and manual OpenAI-compatible
- [x] `yoda setup` / `doctor` / `serve`
- [x] Discovery: filesystem, localhost DB ports, `.env` connection strings, docker, opt-in subnet probe
- [x] Connectors: CSV/TSV, Excel, Parquet, JSON, SQLite, Postgres, MySQL, MongoDB; MSSQL and Oracle as extras
- [x] DuckDB warehouse + catalog + profiler + BM25 schema retrieval + incremental refresh
- [x] Deep agent (tools, subagents, memory, todo planning) + fast path + read-only guard
- [x] CLI + REPL with slash commands, streaming render, pixel banner
- [x] Charts (terminal + PNG), export (csv/xlsx/md), reports
- [x] Demo dataset + test suite

## v0.2: Quality, safety and learning (built)

- [x] Evaluation harness: 49 questions over the demo data with gold SQL, a guardrail suite, a feedback suite (`evals.md`)
- [x] Guardrails gateway on every model call, plus a local OpenAI-compatible proxy (`gateway.md`)
- [x] Feedback: 👍 / 👎 / corrections in the web UI, REPL and CLI; verified example bank; behaviour signals (`learning.md`)
- [x] `auto` mode: fast loop first, deep agent as fallback, chosen from eval results
- [x] Local web UI, `yoda web` (`web.md`)
- [x] LoRA fine-tuning from feedback with an eval gate, `yoda train` (`learning.md`)

## v0.3: Quality, continued

- Evaluate Qwen2.5-14B and Qwen3 with the eval suite and set their modes from the results.
- A second eval suite on a different business (for example a service company with invoices and timesheets), so
  scores are not tied to one dataset.
- Make the deep agent follow the column notes and date ranges as well as the fast loop does.
- Semantic layer: user-defined metrics such as `revenue`, `gross_margin` and `active_customer` in `.yoda/metrics.yaml`.
- Guardrail patterns in more languages; intent check in the gateway proxy.
- Serve fine-tuned adapters on Ollama (GGUF conversion).

## v0.4: More sources and documents

- Google Sheets / OneDrive exports, QuickBooks/Xero CSV templates, Access via mdbtools.
- PDF and Word documents (invoices, contracts) through local embeddings and RAG.
- Scheduled refresh (`yoda ingest --watch`).

## v0.5: Team use

- A shared office server mode: one GPU box serving several laptops over an OpenAI-compatible API.
- Role-based source visibility.

## Naming / branding note

"Yoda" is a trademark of Lucasfilm Ltd. The name is fine as an internal or working codename. **Before any public, open-source or commercial release, rename the product** (candidates: *sage*, *owlet*, *askme*). The mascot is an original owl-sage character, which keeps the visual identity free of third-party IP.
