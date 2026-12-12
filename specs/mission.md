# Mission: yoda

> A data analyst that runs entirely on the company laptop.

## Problem

Small and medium businesses (SMBs) keep their data in scattered places:
- Excel workbooks on someone's desktop
- CSV exports from the accounting tool
- a Postgres or MySQL database behind the shop's website
- a MongoDB used by a custom app
- a SQLite file inside some desktop software

The owner wants to ask simple questions, such as *"Which customers stopped ordering this quarter?"* or *"What is our gross margin by product line?"*, but:

- there is no data team, and nobody knows SQL;
- cloud BI tools and hosted LLMs mean sending confidential customer and financial data to third parties, which is often not allowed or not trusted;
- enterprise tools are too expensive and too complex for a 5–200 person company;
- the data is not in one place, so even an analyst would first spend days finding and joining it.

## Solution

**yoda** is a command-line harness, installed with a single command, that:

1. **Discovers.** It scans the local filesystem, and the local network if the user opts in, for spreadsheets, flat files and database servers.
2. **Connects.** With explicit consent, and credentials the user types in, it opens **read-only** connections to those sources.
3. **Stores.** It copies or attaches the data into one local analytical store (DuckDB), alongside a catalog that profiles every table and column.
4. **Answers.** It lets anyone ask business questions in plain language. A **local** Qwen model turns each question into SQL, runs it, checks the result and explains the answer. It can also draw charts and write reports.
5. **Fits the machine.** It detects the hardware and picks the smallest model that will run well. It suggests lighter models when speed matters more than depth.

Nothing leaves the machine. The only exception is the one-time download of the model weights and runtime.

## Target users

| Persona | Need |
|---|---|
| **Owner / GM** of a 5–50 person business | Quick answers about sales, customers, cash and stock, without learning tools |
| **Office or operations manager** | Monthly reports pulled together from several spreadsheets and the shop DB |
| **Accountant / bookkeeper** | Checking and reconciling numbers across exports |
| **Freelance IT / MSP** serving SMBs | A private "ask your data" box they can drop onto a client laptop |

## Principles

1. **Local-first, private by default.** Models run locally. There is no telemetry and no cloud APIs.
2. **Read-only toward sources.** yoda never writes to, alters or deletes anything in a source system. Every query it runs is checked to be read-only.
3. **Consent before access.** Discovery only *lists* what it finds. Connecting, ingesting and network scans each need an explicit action from the user.
4. **Runs on a basic laptop.** CPU-only machines with 8 GB of RAM are first-class. A GPU is an accelerator, not a requirement.
5. **Show the work.** Every answer shows the SQL that produced it and the tables it touched, so a human can verify it.
6. **Small model, smart harness.** Compensate for small models with good retrieval (schema search), guard rails, retries and planning. Do not demand a large model.
7. **Familiar UX.** A conversational terminal REPL with slash commands, in the style of Claude Code.

## Non-goals (v0.x)

- Writing back to source systems (ETL, data entry, CRUD).
- Real-time streaming analytics.
- Multi-user server or web UI. This may come later; v0.x is single user, local CLI.
- Hosted / cloud LLM providers. The provider interface permits them, but they are not shipped or promoted.
- Breaking into or guessing credentials for discovered systems. yoda never guesses passwords.

## Success metrics

| Metric | Target for v0.1 |
|---|---|
| Time from install to first answer, using the demo dataset | < 10 min, including the model download on broadband |
| Correct answers on the built-in SMB question set (demo data) | ≥ 80 % with the 7B model, ≥ 60 % with the 1.5B–3B models |
| Answer latency, simple aggregate question, 7B on GPU | < 10 s |
| Answer latency, simple aggregate question, 3B on CPU (8 cores) | < 45 s |
| Writes to source systems | **0**, guaranteed by guard tests |
