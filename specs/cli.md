# CLI specification: yoda

## Branding

- **Name:** `yoda`. The tagline is *"Ask your business data. Locally."*
- **Mascot:** an *original* pixel-art character drawn for this project: a small green owl-sage with round glasses holding a glowing cyan data cube. It is rendered with Unicode half-blocks (`▀`), with a different truecolor foreground and background per cell, so each terminal row shows two pixel rows. The sprite is 16×16 px, which takes 8 terminal rows.
- **Wordmark:** "YODA" in green block letters beside the mascot. Below it come the tagline, the version, the active model and the workspace.
- **Palette:** greens `#2E7D32 #43A047 #81C784`, cyan accent `#26C6DA`, amber highlight `#FFB300`.
- On terminals narrower than 60 columns, or when stdout is not a TTY, only a single-line wordmark is printed. `--no-banner` / `YODA_NO_BANNER=1` turns the banner off entirely.

## Global options

| Option | Meaning |
|---|---|
| `--workspace PATH` / `-w` | Workspace directory (default: current dir; `.yoda/` is created inside) |
| `--model NAME` | Override the configured model for this invocation |
| `--no-banner` | Suppress the banner |
| `--verbose` / `-v` | Show tool calls and debug logs |
| `--version` | Print the version |

## Commands

| Command | Description |
|---|---|
| `yoda` | Start the interactive REPL (the default when no subcommand is given) |
| `yoda init` | Create `.yoda/` in the workspace and print the next steps |
| `yoda doctor` | Report hardware, runtime status, model status, warehouse stats and problems found |
| `yoda setup [--runtime auto\|vllm\|ollama] [--model ID] [-y]` | Detect the hardware, plan the runtime and model, confirm, install, pull the model, health-check and save the config |
| `yoda models list` | Show the catalog, marking which models fit this machine and which is active |
| `yoda models suggest` | Rank the models that fit, with estimated speed and memory, and highlight lighter or faster alternatives |
| `yoda models pull ID` | Download a model with its runtime |
| `yoda models use ID` | Make a model active (pulling it first if needed) |
| `yoda serve` | Start the model runtime in the foreground (vLLM); for Ollama, check that the daemon is up |
| `yoda scan [PATHS...] [--network] [--no-files] [--no-db] [--max-depth N] [-y]` | Discover sources. With no paths, scan default roots (home: Documents, Desktop, Downloads, plus the workspace). `--network` asks for consent first |
| `yoda sources list` | Table of sources: id, kind, location, status, tables, last sync |
| `yoda sources show ID` | Details plus the datasets inside |
| `yoda sources add URL_OR_PATH [--name N]` | Add a source by hand (e.g. `postgresql://user@host/db`, `mongodb://host/db`, `./sales.xlsx`) |
| `yoda sources remove ID [--purge]` | Forget a source; `--purge` also drops its warehouse tables |
| `yoda connect ID` | Ask for credentials (stored in the keyring), test the connection and mark the source connected |
| `yoda ingest [ID...] [--refresh] [--limit ROWS] [--describe]` | Load or refresh data into the warehouse. `--describe` asks the LLM for one-line table descriptions |
| `yoda tables [--source ID]` | List warehouse tables with row counts and descriptions |
| `yoda describe TABLE` | Columns, types, null %, distinct values, top values, sample rows |
| `yoda sql "QUERY" [--export file.csv\|.xlsx]` | Run read-only SQL directly |
| `yoda ask "QUESTION" [--fast] [--deep] [--chart]` | Answer one question and exit |
| `yoda web [--port 8765] [--no-open]` | Open the local web UI (see `web.md`) |
| `yoda eval run\|report\|compare` | Measure answer quality and guardrails (see `evals.md`) |
| `yoda gateway test\|log\|serve` | Try the guardrails on a text, read their log, or run them as a local OpenAI-compatible proxy (see `gateway.md`) |
| `yoda feedback good\|bad\|fix\|list\|stats\|examples\|export\|reset` | Rate answers, manage the example bank, export training data (see `learning.md`) |
| `yoda train setup\|status\|run\|use\|rollback` | Fine-tune the local model on feedback, gated by an eval (see `learning.md`) |
| `yoda report "TOPIC" [--out PATH]` | Write a multi-section markdown report with charts (deep agent + report-writer subagent) |
| `yoda memory [show\|add TEXT\|clear]` | Manage the business glossary / facts the agent remembers |
| `yoda config get KEY` / `set KEY VALUE` / `show` | Inspect or change configuration |
| `yoda demo [--out DIR]` | Generate a realistic SMB demo dataset (sales.xlsx, customers.csv, inventory.sqlite, expenses.csv) |

## REPL

- Prompt: `yoda ❯`, plus a bottom toolbar showing ` model: qwen2.5:3b (ollama) │ ws: ~/acme │ 12 tables │ /help`.
- Plain text is treated as a business question and goes to the agent. The answer streams back with:
  - a dim line for each tool call, e.g. `⚙ run_sql`, with a syntax-highlighted SQL panel;
  - a result table, at most 20 rows;
  - the final answer rendered as markdown.
- With data loaded, startup lists suggested questions; typing its number asks one.
- After the first few answers a dim line reminds the user of `/good`, `/bad` and `/fix`.
- `/chart` and `/export` are recorded as behaviour signals for the last answer.
- History is stored in `.yoda/history`, with up/down navigation and Ctrl-R search.
- Multiline input: end a line with `\`, or use Esc+Enter.
- Ctrl-C cancels the current answer; Ctrl-D exits.

| Slash command | Action |
|---|---|
| `/help` | List commands |
| `/scan [paths] [--network]` | Same as `yoda scan` |
| `/sources` | List sources |
| `/connect ID` | Connect a source |
| `/ingest [--refresh]` | Ingest |
| `/tables` | List tables |
| `/describe TABLE` | Describe a table |
| `/sql QUERY` | Run read-only SQL |
| `/chart` | Chart the last result table |
| `/export FILE` | Export the last result table (csv/xlsx/md) |
| `/report TOPIC` | Generate a report |
| `/model [ID]` | Show or switch the active model |
| `/models` | Show suggestions |
| `/fast` | Switch mode: auto → fast → deep |
| `/good` | 👍 the last answer: its query becomes a verified example |
| `/bad [REASON]` | 👎 the last answer |
| `/fix SELECT …` | Teach the right query for the last answer (run first, then saved) |
| `/suggest` | Questions asked often, verified ones, and starters from the catalog |
| `/feedback` | Feedback stats |
| `/eval [SUITE]` | Run an eval suite |
| `/memory [add TEXT]` | Show or add business facts |
| `/clear` | Start a new conversation thread |
| `/doctor` | Health report |
| `/exit` | Quit |

## Exit codes

| Code | Meaning |
|---|---|
| 0 | OK |
| 1 | User error (bad args, unknown source) |
| 2 | Runtime/model unavailable |
| 3 | Guard rejected the query |
| 130 | Interrupted |
