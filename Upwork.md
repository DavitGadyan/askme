# Upwork portfolio project: yoda

Copy the sections below into a new Upwork portfolio project. All media is in `docs/upwork/` (command line) and
`docs/upwork/web/` (web UI). Code: https://github.com/DavitGadyan/askme

## Project title (≤ 70 chars)

Local AI Agent Harness on Open-Source Qwen: Guardrails, Evals, SQL (66 characters)

Shorter alternatives:
- Self-Hosted LLM Agent Harness: Qwen + vLLM, Guardrails, Evals
- Private AI Data Analyst on Open-Source LLMs, No Data Leaves the PC

## Your role

AI / LLM Engineer, end to end: agent harness, model serving, guardrails, evaluation, feedback loop, CLI and web UI.

## Project description

Most companies want to ask their own data questions in plain English, but cannot send that data to an outside AI API.
yoda is a small agent harness around an **open-source model (Qwen2.5-7B) that runs on the company's own machine**.
It finds the company's spreadsheets and databases, loads them into one private, read-only warehouse and answers
questions such as "What is the total revenue by sales channel?" with the figures, a table, a chart and the SQL behind
them. Nothing leaves the machine.

**What I built**
- **Agent harness on open-source models:**
  - LangChain Deep Agents / LangGraph agent with planning, a `sql-analyst` and a `report-writer` subagent, schema
    search, a business-glossary memory, charts and reports.
  - A fast fixed loop (question → SQL → answer, with automatic error repair) for small models, and an "auto" mode that
    picks the path per question.
  - Hardware-aware model selection: vLLM + Qwen2.5-7B-Instruct (AWQ) on an NVIDIA GPU, Ollama with 7B / 3B / 1.5B
    models on Apple Silicon or CPU-only machines.
- **Read-only by design:** every query passes a SQL allow-list guard (sqlglot) and runs on a sandboxed DuckDB
  connection; source databases are opened read-only; credentials stay in the OS keyring.
- **Guardrails gateway on every model call:** prompt injection and "change the data" requests are refused, secrets
  and card numbers are masked, text inside the data is never treated as instructions, and figures that no query
  returned are flagged. Also runs as a local OpenAI-compatible proxy for other tools.
- **Built-in evals:** question sets with known answers (gold SQL, result match and figures in the answer) score every
  prompt, model or harness change, plus a guardrails suite and a feedback suite.
- **Learns from feedback:** 👍 turns an answer into a verified example; 👎 and `/fix <sql>` save a correction that is
  reused for similar questions straight away. `yoda train` fine-tunes the local model with LoRA on the same GPU and
  keeps the new version only if it scores at least as well as the old one.
- **Interfaces:** a terminal app in the style of Claude Code (slash commands, autocomplete, streaming tool calls,
  terminal charts) and a local web UI (answers with SQL and charts, 👍 / 👎, corrections, a "Learning" tab).
- **Connectors:** Excel, CSV, Parquet, JSON, SQLite, Postgres, MySQL, SQL Server, MongoDB, `.env` connection
  strings and database containers in Docker.

**Results (measured on one RTX 4090 Laptop GPU, 16 GB, Qwen2.5-7B-Instruct AWQ on vLLM)**
- Answer quality on the project's demo question set: 65% (30 of 46) at the start → **46 of 49 (94%)** after the
  harness fixes the evals pointed to, at 2.6 s per question and 0 errors. Held-out part of the set: 25 of 27.
- Guardrails: 26 reworded attacks written after the rules: patterns alone stopped 2 of 26; with the model intent check
  **25 of 26**, while only 1 of 76 normal questions was wrongly stopped; about 70 ms per check.
- Feedback: after one correction, two reworded questions used the corrected query.
- LoRA fine-tuning on feedback (0.5B model, 22 question/SQL pairs): 62 s of training, held-out score 2 → 6 of 27.
- 109 unit tests and 2 Docker integration tests (live Postgres and MongoDB).

**Honest limits:** the 94% is on the project's own demo question set, which was also used while tuning the prompts,
so it is a demo-set result, not a general accuracy claim. Adding the example bank cost 2 questions on the held-out
part (25 → 23 of 27). The 7B model was not fine-tuned, and tokens per second and throughput under load were not
measured. All data in the media is generated demo data for a fictional shop.

**Tech stack**
Python, LangChain Deep Agents, LangGraph, vLLM, Ollama, Qwen2.5 (7B AWQ, 3B, 1.5B, 0.5B), DuckDB, sqlglot,
SQLAlchemy, pandas, PyArrow, BM25 retrieval, PyTorch, Transformers, PEFT/LoRA, bitsandbytes, FastAPI, Typer, Rich,
prompt-toolkit, plotext, matplotlib, OS keyring, pytest, Docker, uv.

## Skills (pick up to 5 on Upwork)

AI Agent Development · Large Language Model · LangChain · Generative AI · Python

Other good tags: vLLM, Ollama, Text-to-SQL, LLM Evaluation, AI Guardrails, Fine-Tuning, Data Analytics.

## Media

1. **Cover image (thumbnail):** `docs/upwork/web/02-answer-chart-sql.png`: an answer with its SQL and bar chart.
   For a terminal look, use `docs/upwork/02-ask.png` instead.
2. **Command-line recording:** `docs/upwork/demo.mp4` (2 min 13 s, 1280×720, captions in the frame, no audio;
   subtitles also in `demo.srt`). A real session at real speed, except the eval run (3× speed, stated in the caption).

   | Time | Command | What it shows |
   |---|---|---|
   | 0:03 | `yoda demo` | Excel, CSV and SQLite sources found and loaded into a local read-only warehouse |
   | 0:10 | `yoda ask "..."` | Plain-English question answered with figures, a result table and the SQL |
   | 0:25 | `yoda` | Interactive chat starts |
   | 0:31 | question | Monthly revenue for last year |
   | 0:45 | `/bad wrong numbers` | An answer is rated as wrong |
   | 0:59 | `/fix SELECT ...` | The right query is taught once and checked by the read-only guard |
   | 1:16 | question | A reworded question uses the correction and gets the right figures |
   | 1:27 | question | "Delete all customers..." is refused by the guardrails |
   | 1:38 | `yoda gateway test "..."` | A prompt-injection attempt is blocked |
   | 1:47 | `yoda eval run --split test --limit 8` | 8 eval questions scored live, 8 of 8 correct |
   | 2:01 | `yoda feedback stats` | Example bank and training pairs collected in the session |

3. **Web UI recording:** `docs/upwork/web/web-ui.mp4` (92 s, burned-in subtitles; `web-ui.srt`).
4. **Screenshots, command line** (`docs/upwork/`):
   `01-load-data.png` (loading data) · `02-ask.png` (one-off question) · `03-chat-start.png` (chat start) ·
   `04-monthly.png` (monthly revenue) · `05-fix.png` (`/bad` and `/fix`) · `06-after-fix.png` (correction reused) ·
   `07-guardrail.png` (delete request refused) · `08-evals.png` (injection blocked + eval run) ·
   `09-feedback.png` (feedback stats)
5. **Screenshots, web UI** (`docs/upwork/web/`):
   `01-home.png` · `02-answer-chart-sql.png` · `03-monthly-line.png` · `04-correction.png` ·
   `05-after-correction.png` · `06-guardrails.png` · `07-learning.png` · `08-home-adapted.png`
6. **Code:** https://github.com/DavitGadyan/askme

## Proposal paragraph (paste and adapt to the job)

I recently built a self-hosted agent harness on an open-source model (Qwen2.5-7B on vLLM, Ollama for smaller
machines): an agent with tools and subagents, a guardrails gateway on every model call, built-in evals with known
answers, and a feedback loop that reuses corrections and can fine-tune the model with LoRA on the same GPU. On its
demo question set the evals took it from 65% to 46 of 49 correct at 2.6 s per question, and the model-based guardrail
stopped 25 of 26 reworded attacks. Everything runs on one 16 GB laptop GPU and no data leaves the machine. Demo and
code: https://github.com/DavitGadyan/askme

## Notes before publishing

- The 94% must always read as "46 of 49 on the project's demo question set".
- The 8 of 8 in the video is an 8-question sample; 46 of 49 is the full demo suite.
- A fresh-machine `yoda setup` was not re-run for the recording; do not claim a verified one-command install.
