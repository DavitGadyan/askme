# Web UI (`yoda web`)

A small local web app for people who do not use a terminal. FastAPI + uvicorn serve one static page
(`src/yoda/web/static/index.html`): plain HTML, CSS and JavaScript, no build step, no CDN, works offline.

## Security

- Binds to 127.0.0.1 only.
- A random token is generated at every launch and carried in the URL that `yoda web` prints and opens. The page
  sends it as `X-Yoda-Token`; API calls without it get 401.
- Requests with an `Origin` different from the server's own host get 403, so other sites open in the browser
  cannot drive it.
- The UI goes through the same `Runner`, gateway and `Session.query` as the CLI. `/api/sql` and `/api/fix` are
  guarded and read-only.

## Screens

**Ask**
- Suggestion chips on the home screen (★ asked often, ✓ verified by the user, then starters from the catalog).
- Each answer is a card: the answer text, the result table, collapsible SQL, a chart button (bars for categories,
  a line for time), CSV download, copy SQL.
- 👍 Right / 👎 Wrong. After 👎: reason chips and an editor to fix the SQL, which is run and saved as the correct
  query.
- Follow-up chips under the answer. Guardrail refusals are shown as such, and unverified figures are highlighted.
- Sidebar: tables (most used first) and recent questions with their ratings.

**Learning**
- Questions asked, approval rate, corrections, example bank size and reuse, per-day table.
- What the UI adapted to, and a "Reset personalisation" button.
- The example bank with a remove button per example.
- Eval runs with scores.
- Guardrail counters and the recent decisions.
- Fine-tuning readiness and a button to export the training data.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/?t=TOKEN` | the page |
| GET | `/api/state` | model, tables, suggestions, preferences, recent questions |
| POST | `/api/ask` | `{question, mode?}` → NDJSON stream of runner events, ending with `done` (answer, SQL, rows, follow-ups, interaction id) |
| POST | `/api/sql` | guarded read-only SQL |
| POST | `/api/feedback` | `{interaction_id, rating, reason?}` |
| POST | `/api/fix` | `{interaction_id, sql}`: run, then save as the correct query |
| POST | `/api/event` | behaviour event (whitelisted kinds) |
| POST | `/api/prefs`, `/api/reset` | set a display preference, reset personalisation |
| DELETE | `/api/examples/{id}` | remove an example |
| POST | `/api/export-dataset` | write `sft.jsonl` / `dpo.jsonl` |
| GET | `/api/insights` | data for the Learning tab |

One question is answered at a time per server. At most 200 result rows are sent to the browser.

## Command

`yoda web [--port 8765] [--no-open]`
