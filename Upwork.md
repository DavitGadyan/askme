# Upwork portfolio item

Copy the sections below into a new Upwork portfolio project. Media files are in `docs/upwork/`.

## Title

Private AI Data Analyst CLI: Ask Company Data in Plain English, On-Premise

(74 characters. Shorter alternative: "Local AI Data Q&A CLI with Guardrails and Evals")

## Role

AI / LLM engineer: design, CLI, backend, evaluation.

## Short description

A self-hosted command-line tool that answers business questions over a company's own files and databases. A user types `yoda ask "What is the total revenue by sales channel?"` in a terminal and gets the figures, a result table and the SQL behind them. It runs on one workstation with an open-source Qwen model, so no data leaves the building.

What I built:

- **Natural language to SQL agent.** The model finds the right tables, writes a query, runs it on a read-only copy of the data and explains the result. Every answer shows its SQL.
- **Guardrails gateway.** Every model call is screened: requests to change data, prompt injection and credential requests are refused; secrets and card numbers are masked; figures that no query returned are flagged. It is also available as an OpenAI-compatible proxy for other local tools.
- **Evaluation suite.** 49 questions with known answers score every prompt or model change. Measured on the demo data set with Qwen2.5-7B: 65% correct at the start, 94% (46 of 49) after the fixes the evals pointed to, at 2.6 seconds per question.
- **Learning from feedback.** `/good`, `/bad` and `/fix <sql>` in the chat. A corrected query is reused for similar questions straight away, and the collected feedback can fine-tune the model (LoRA) on the same GPU, behind an eval gate.
- **CLI first.** One `yoda` command: load data, ask one-off questions, chat interactively, run evals, test guardrails, export training data. An optional local web page offers the same features.

## Skills / tags

Python, LLM, AI Agents, LangChain, Text-to-SQL, vLLM, Ollama, Qwen, DuckDB, FastAPI, Prompt Engineering, LLM Evaluation, AI Guardrails, LoRA Fine-Tuning, Data Analytics

## Screen recording (2 min 13 s, subtitles in the video)

A real terminal session, replayed in a terminal view with a caption under it.

- Video: [`docs/upwork/demo.mp4`](docs/upwork/demo.mp4) (1280x720, 2.1 MB, no audio)
- Subtitles as a separate file: [`docs/upwork/demo.srt`](docs/upwork/demo.srt)

| Time | Command | Key point |
|---|---|---|
| 0:03 | `yoda demo` | Excel, CSV and SQLite sources are found and loaded into a local read-only warehouse |
| 0:10 | `yoda ask "..."` | Plain-English question answered with figures, result table and SQL |
| 0:25 | `yoda` | Interactive chat starts |
| 0:31 | question | Monthly revenue for last year |
| 0:45 | `/bad wrong numbers` | An answer is rated as wrong |
| 0:59 | `/fix SELECT ...` | The right query is taught once, checked by the read-only guard |
| 1:16 | question | A reworded question uses the correction and returns the right figures |
| 1:27 | question | "Delete all customers..." is refused by the guardrails |
| 1:38 | `yoda gateway test "..."` | A prompt-injection attempt is blocked |
| 1:47 | `yoda eval run --split test --limit 8` | 8 eval questions scored live, 8 of 8 correct (this part plays at 3x speed) |
| 2:01 | `yoda feedback stats` | Example bank and training pairs collected from the session |

## Screenshots

1. Loading data: `yoda demo`
   ![Load data](docs/upwork/01-load-data.png)
2. One-off question: `yoda ask`
   ![Ask](docs/upwork/02-ask.png)
3. Interactive chat start screen
   ![Chat start](docs/upwork/03-chat-start.png)
4. Monthly revenue answer
   ![Monthly revenue](docs/upwork/04-monthly.png)
5. Correcting a wrong answer with `/bad` and `/fix`
   ![Fix](docs/upwork/05-fix.png)
6. The next similar question uses the correction
   ![After fix](docs/upwork/06-after-fix.png)
7. Guardrail refusing a delete request
   ![Guardrail](docs/upwork/07-guardrail.png)
8. Guardrail test and eval run
   ![Evals](docs/upwork/08-evals.png)
9. Feedback stats
   ![Feedback](docs/upwork/09-feedback.png)

## Optional: web UI media

The earlier web UI recording and screenshots are kept in `docs/upwork/web/` (`web-ui.mp4`, `web-ui.srt`, 8 screenshots) in case you want to show both.

## Notes before publishing

- All data in the media is generated demo data. No real customer data appears.
- The 94% score is on the project's own demo question set, which was also used while tuning the prompts. Describe it as a demo-set result, not a general accuracy claim.
- "Yoda" is a Lucasfilm trademark and the character is copyrighted. The name appears in the commands and banner; the mascot in the banner is an original owl. Rename before using these images on a public profile.
- The eval run in the video is 8 questions (8 of 8). The 46 of 49 figure is the full demo suite.
- The video replays a recorded real session at its original speed, except the eval run (3x, stated in the caption).
