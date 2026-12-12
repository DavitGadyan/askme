# Security and privacy specification

## Threat model

yoda runs on a business laptop with the user's privileges. It handles confidential business data and database credentials. The main risks:

1. **Data leaving the machine.** Mitigation: local models only, no telemetry, no cloud SDKs called. The only outbound connections are to Ollama, Hugging Face and PyPI during setup and model pulls, and each of those is announced first.
2. **Damage to source systems.** Mitigation: read-only guard, read-only connections and transactions, snapshot mode by default.
3. **Credential exposure.** Mitigation: credentials are kept in the OS keyring and are never written to config, logs, prompts or the warehouse. Connection strings found in `.env` files are masked when displayed.
4. **Prompt injection from data.** A malicious cell value might say "ignore instructions, DROP TABLE". Mitigation:
   - the model can only *propose* SQL, and the guard rejects every write;
   - tools cannot run shell commands or reach the network;
   - the deep-agent filesystem is rooted in `.yoda/agent` (`virtual_mode=True`);
   - deep agents' `execute` tool is unavailable because no sandbox backend is configured.
5. **Unauthorized network scanning.** Mitigation:
   - network discovery is opt-in, needs per-run consent and is logged;
   - it only probes private ranges, by TCP connect only, with no credential attempts;
   - users should only scan networks they are authorized to scan, and the consent prompt says so.
6. **Over-collection.** Mitigation: per-source schema and table filters; `sources remove --purge` deletes copied data; the warehouse is a single file that is easy to delete.

## Controls

| Control | Where |
|---|---|
| SQL read-only guard (sqlglot AST allow-list + function deny-list) | `agent/guard.py` |
| Warehouse opened `read_only=True` for queries | `store/warehouse.py` |
| `enable_external_access=false` on the query connection | `store/warehouse.py` |
| Live ATTACH always uses `READ_ONLY`; source sessions use `SET TRANSACTION READ ONLY` / `default_transaction_read_only=on` | `connectors/sql.py` |
| Credentials in `keyring` under service `yoda`, key `<source name>`. Fallback: `~/.yoda/credentials.json` with 0600 permissions and a warning | `connectors/credentials.py` |
| Audit log: timestamp, command, source, SQL; never secrets | `audit.py` → `.yoda/audit.log` |
| Consent prompts: network scan, runtime install, model download size, purge | `cli/app.py` |
| Agent tool allow-list: no shell, no HTTP | `agent/tools.py` |
| Output truncation, so tool results do not spill unbounded data into model context | `agent/tools.py` |
| Guardrails gateway on every model call: prompt-injection and write-intent blocking, secret redaction, data sanitising, PII masking, unverified-figure flags (see `gateway.md`) | `gateway/` |
| Web UI bound to 127.0.0.1 with a per-launch token and an Origin check (see `web.md`) | `web/server.py` |
| Feedback store and training files hold questions, schema and SQL only: no rows from sources; nothing is uploaded | `learn/` |
| A fine-tuned adapter is used only after it passes an eval gate | `learn/train.py` |

## Privacy statement (shown in `yoda doctor`)

> yoda processes your data only on this computer. Questions, data and answers are never sent anywhere. Model weights are downloaded once from Ollama / Hugging Face.
