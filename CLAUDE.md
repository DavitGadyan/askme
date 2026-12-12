# yoda: dev notes

- Specs in `specs/` are the source of truth. Update them when behaviour changes.
- Layout: `src/yoda/{cli,agent,gateway,learn,evals,web,store,connectors,discovery,models,reports}`. See `specs/architecture.md`.
- Run tests: `uv run pytest`. The Docker integration tests: `uv run pytest -m integration -o addopts=""`.
- Tests never need a live LLM: use `tests/fakes.py::ScriptedChatModel` (supports `bind_tools`).
- Invariants:
  - Every user- or LLM-provided SQL goes through `Session.query` → `agent/guard.py` → read-only DuckDB connection. Never execute model SQL on `Warehouse.rw()`.
  - Never persist or log secrets. Credentials go to `connectors/credentials.py` (keyring).
  - Discovery lists only. Reading data requires `ingest`; network scans require `--network` + consent.
  - Every chat model comes from `models/factory.chat_model(..., gateway=...)` so calls pass the guardrails. Do not call a runtime's `chat_model` directly in user-facing paths.
  - Only an explicit 👍 or a correction creates a verified example. Behaviour events only re-rank. Corrections must run through `Session.query` before they are stored.
  - Never show rejected SQL to the model (it copies it). The eval test split is never trained on or added to the example bank.
- Prompt, retrieval or model changes: run `yoda eval run` before and after (needs a model; `--suite guardrails` does not) and record the scores in `specs/evals-results.md`.
- New model: add an entry to `src/yoda/models/catalog.yaml`. New source kind: add a connector plus `connectors/registry.py`.
- CLI output uses Rich via `cli/render.py`; keep the green palette (#2E7D32 #43A047 #81C784, accent #26C6DA, #FFB300).
