# Agent specification

There are three modes, chosen by the model's `agent_mode`, by `--fast` / `--deep`, or by `/fast`:

- **auto** (default for models of 3B and up): the fast loop first; if it finds no working query, the deep agent.
- **fast**: the fixed NL → SQL loop only.
- **deep**: the tool-calling Deep Agent (always used for reports).

Around both paths, `Runner.ask` (`agent/runner.py`) does the same things in order:

1. **Guardrails** on the question (`gateway.md`): pattern checks, then in auto/deep mode the model's own intent
   classification. A blocked question gets a refusal and no model call.
2. **Example bank**: verified question → SQL pairs from the user's feedback that resemble the question are added
   to the prompt (`learning.md`).
3. The answer, with every model call wrapped by `GuardedChatModel`.
4. **Logging** to the feedback store, so the answer can be rated; a quick rephrase of an unrated answer is
   recorded as a weak negative signal.

## What the harness does for the model

Small models are weak at a few specific things. Evals showed each of these, and the harness now does them:

- **Dates** (`prompts.date_anchors`): the prompt carries literal ranges for this/last year, month and quarter
  (`last year = 2025: >= '2025-01-01' AND < '2026-01-01'`), to be used only when the question names a period.
- **Column notes** (`store/retrieval.column_note`): category columns list all their values when there are 12 or
  fewer; text month columns (`'2025-03'`) are typed `month` with the correct way to filter them; fractions such
  as a 0.1 discount are typed `rate`, not money.
- **Dialect hints** (`agent/hints.py`): a failed query gets the DuckDB equivalent of the MySQL/SQL Server function
  it used, or the fix for common binder errors, in the retry prompt and the `run_sql` error.
- **Arithmetic in SQL**: percentages, shares and differences must be columns of the result. The gateway flags
  figures in an answer that no query result contains.
- **Follow-ups**: the fast path receives the previous question and its SQL, and keeps that query's tables in
  view. A query the user marked wrong is not carried forward; their correction is.

## Deep mode: LangChain Deep Agents

Built in `agent/builder.py`:

```python
create_deep_agent(
    model=chat_model,
    tools=[list_tables, search_schema, describe_table, run_sql,
           profile_column, make_chart, save_report, remember_fact],
    system_prompt=SYSTEM_PROMPT,           # agent/prompts.py
    subagents=[sql_analyst, report_writer],
    middleware=[TodoListMiddleware()],     # planning for multi-step questions
    backend=CompositeBackend(
        default=StateBackend(),
        routes={"/reports/":  FilesystemBackend(root_dir=ws/.yoda/agent/reports, virtual_mode=True),
                "/memories/": FilesystemBackend(root_dir=ws/.yoda/agent/memories, virtual_mode=True)}),
    memory=["/memories/AGENTS.md"],        # business glossary loaded each turn
    checkpointer=MemorySaver(),
    name="yoda",
)
```

### System prompt (summary)

- **Identity:** "You are yoda, a careful business data analyst working only with the company's local data warehouse (DuckDB SQL dialect)."
- **Workflow:**
  1. `search_schema` with the question's key terms;
  2. `describe_table` on the candidates;
  3. write **one** DuckDB SELECT;
  4. `run_sql`;
  5. if it errors, read the error and fix it, up to 3 times;
  6. answer.
- **Rules:**
  - never invent numbers, and quote only values returned by `run_sql`;
  - always state which tables were used;
  - say so when the data cannot answer the question;
  - prefer aggregates over raw rows;
  - use `LIMIT`;
  - money gets 2 decimals;
  - dates use ISO format.
- **Output format:** a short answer first, then a bullet breakdown, then a `SQL used` fenced block.
- Glossary facts from `/memories/AGENTS.md`, e.g. "fiscal year starts in April", "GM = revenue − COGS".

### Dynamic context (appended to the system prompt; `prompts.context_block`)

- **TODAY's date**, so "last quarter" and "this year" resolve to calendar periods. "Last quarter" means the most recently completed quarter.
- **Table overview:** up to 25 tables with one-line descriptions.
- **Metric hints**, derived automatically: a money column named total/amount/revenue/… becomes the rule `revenue/sales in T = SUM(total)`. Without this, 7B models tend to recompute revenue as `price × qty` and ignore discounts.
- **Join hints:** id-like columns shared between tables, e.g. `stock_levels.warehouse_id = warehouses.warehouse_id`.
- Business facts from memory.
- **One tool per step:** Qwen otherwise emits `describe_table` and `run_sql` in parallel and writes SQL before reading the schema.

### Answer integrity guard (`agent/runner.py`)

If the deep agent called `run_sql` and **every** call failed, its final answer is discarded, because it is not backed by data, and the question is retried with the fast path. Observed with Qwen 7B: after three failed joins it "answered" with invented rows.

### Tools (`agent/tools.py`)

| Tool | Args | Returns |
|---|---|---|
| `list_tables` | `source?: str` | `fqn · rows · description` lines (max 60) |
| `search_schema` | `query: str, k: int = 5` | top-k tables with compact columns `name:type[semantic]` |
| `describe_table` | `table: str` | columns with type, null %, distinct, min/max, top values, plus 3 sample rows |
| `run_sql` | `sql: str, max_rows: int = 40` | markdown table (truncated) + total row count, or an `ERROR: …` message with hints (similar names + the real column list of each referenced table) |
| `profile_column` | `table, column` | distribution summary / histogram buckets |
| `make_chart` | `sql: str, kind: bar\|line\|pie\|scatter, x, y, title` | runs the SQL, saves a PNG under `reports/`, returns the path; the REPL also prints a plotext chart |
| `save_report` | `title, markdown` | writes `reports/<slug>.md`, returns the path |
| `remember_fact` | `fact: str` | appends to `_yoda.facts` and `memories/AGENTS.md` |

Each tool keeps the last result in session state, so the REPL can `/chart` or `/export` it.

### Subagents (`agent/subagents.py`)

- **sql-analyst:** "Use for any question that needs one or more SQL queries." Tools: search_schema, describe_table, run_sql, profile_column. Returns the findings with numbers and the SQL.
- **report-writer:** "Use for multi-part reports / summaries." Tools: all analytic tools + make_chart + save_report.

### Human in the loop

- `remember_fact` and `save_report` outside `/reports/` require approval (`interrupt_on`). The REPL shows an approve/reject prompt.
- `run_sql` never needs approval, because the guard makes it read-only.

### Streaming

`agent.stream(..., stream_mode=["updates","messages"])` is used, or `stream_events(version="v3")` when available. The renderer shows:
- tool-call starts as dim lines;
- SQL in a syntax panel;
- tool results collapsed to 8 lines unless `-v`;
- the final AI message as markdown.

## Fast mode: fixed NL → SQL loop (`agent/fastpath.py`)

For models under 3B, or on request:

1. `search_schema(question, k=4)`, then build a compact schema card: CREATE TABLE-like lines with top values.
2. Prompt: schema card + glossary + question → "Return only one DuckDB SQL SELECT in a ```sql block".
3. Extract the SQL, run it through the guard and execute it.
4. On error, re-prompt with the error and the failed SQL, up to 3 attempts.
5. Prompt: question + SQL + result (≤ 30 rows) → a short natural-language answer, with the instruction to use only these numbers.
6. Return `Answer(text, sql, result_df, tables_used, attempts)`.

The fast path is also the **fallback** when deep mode raises a tool-calling or parse error twice.

## Read-only guard (`agent/guard.py`)

- Parse with `sqlglot.parse(sql, read="duckdb")`.
- Exactly one statement is allowed, and it must be one of: `Select`, `Union`/`Intersect`/`Except`, `With` → Select, `Describe`, `Show`, or `Pragma table_info`.
- **Rejected:**
  - any `Insert`, `Update`, `Delete`, `Merge`, `Create`, `Drop`, `Alter`, `Copy`, `Attach`, `Detach`, `Set`, `Command`, `Install`, `Load`, `Export`, `Import`, `Call`, `Use`, `Pragma` (other than the ones listed above), `Transaction`;
  - function calls to `read_*`/`*_scan` (reading arbitrary files), `glob`, `getenv`, `query`, `query_table`, `system`, `shell`.
- If no `LIMIT` is present, the outer query is wrapped as `SELECT * FROM (<sql>) LIMIT 10000`.
- **Defence in depth:**
  - the warehouse connection is opened `read_only=True`;
  - `SET enable_external_access=false` is applied on the query connection when nothing is attached live; the setting must be applied before ATTACH;
  - live attaches use `READ_ONLY`.
- Every executed statement is appended to `.yoda/audit.log`.
