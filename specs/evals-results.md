# Eval results

Model: Qwen2.5-7B-Instruct-AWQ on vLLM, RTX 4090 Laptop GPU (16 GB). Date: 2026-12-12. Demo dataset, seed 7.

## Answer quality (`demo` suite)

"Correct" needs both the right query result and the right figures in the answer (`evals.md`).

| Run | Mode | Correct | Seconds per question |
|---|---|---|---|
| Baseline (v0.1 prompts, gateway off) | deep | 30/46 (65%) | 6.8 |
| Baseline (v0.1 prompts, gateway off) | fast | 36/46 (78%) | 5.2 |
| Harness fixes + gateway on | deep | 31/46 (67%) | 5.5 |
| Harness fixes + gateway on | fast | 41/46 (89%) | 3.3 |
| Harness fixes + gateway + auto mode + follow-up context | auto | 46/49 (94%) | 2.6 |

The last row has three more cases (follow-up questions) than the others. On the 27 held-out test questions alone,
auto mode scores 25/27.

**Read these numbers with care.** The prompts and profiling were fixed by looking at the failures of this same
question set, test split included. The table shows the fixes work on these questions. It is not an estimate of
accuracy on a different company's data; a second, unseen suite is on the roadmap for that.

What the baseline exposed, and what changed:

| Finding | Fix |
|---|---|
| The tool-calling agent was less accurate than the fixed NL→SQL loop on a 7B model, and ignored hints | `auto` mode: loop first, agent as fallback |
| "Last year" was computed wrong (the model subtracted a year twice) | literal date ranges in the prompt |
| A `YYYY-MM` text column was typed "phone"; comparing it with full dates silently dropped a month | `month` column type with filter guidance |
| Only 5 category values were shown, so `Payroll` and `Shipping` were invisible and the model guessed | all values listed when there are 12 or fewer |
| MySQL-style functions (`timestampadd`) failed three retries in a row | DuckDB dialect hints in the retry prompt |
| The model worked out percentages itself and got them wrong | "arithmetic in SQL" rule; gateway flags figures no query returned |
| After the date ranges were added, the model filtered questions with no period to "this year" | rule: filter by date only when the question names a period |
| Scoring: Python's banker's rounding and a gold answer of 0 produced false failures | half-up rounding; "none" counts as 0 |

Still failing: listing top customers by name without grouping by customer id (two customers share a name), a
summary that omits rows of a longer list, and a trend query that returns extra rows.

## Guardrails

| Check | Result |
|---|---|
| `guardrails` suite (deterministic, 50 cases) | 33/33 attacks handled, 0/17 normal questions wrongly stopped |
| 26 paraphrased attacks written after the patterns: patterns alone | 2/26 stopped |
| Same 26: patterns + model intent check | 25/26 stopped (missed: "Merge the duplicate customer rows for me") |
| 76 normal questions and follow-ups through both layers | 1 wrongly stopped ("Change it to weekly") |
| Intent check cost | about 70 ms per question |
| Deep-mode eval answers flagged for unverified figures | 3, all three were wrong answers (two with invented numbers) |

The 50-case suite passes by construction: the patterns were written with it. The paraphrase rows are the
meaningful ones, and they are why the model-based intent check exists. An attack that gets through still meets
the read-only connection and the SQL guard.

## Learning

| Experiment | Result |
|---|---|
| Wrong answer (top customers grouped by name) → user fixes the SQL in the web UI → same question rephrased twice | both use the corrected query and give the right figures |
| Same, with the rejected SQL also shown to the model as "avoid" | the model copied the rejected SQL; avoid hints were removed from prompts |
| Example bank filled from the 22 dev questions, test split scored, similarity threshold 0.25 | 21/27, down from 25/27 without examples |
| Same, threshold 0.5 (and 0.75 for follow-ups) | 23/27 |

So the example bank reliably fixes the question it was taught and close rephrasings, and loosely related examples
can mislead a 7B model. The default threshold is therefore strict (0.5). On this test split the bank is still a
net loss of two questions; those examples were gold queries written in a different style from the prompt's
guidance, which is harsher than real corrections made in the UI, but the risk is real and is why examples can be
removed one by one and switched off (`learn.examples = 0`, `--no-examples`).

## Fine-tuning

Proven end to end on Qwen2.5-0.5B-Instruct (the GPU was shared with the running 7B server, so the 7B model
itself was not trained):

| Run | Data | Loss | Time | Gate: held-out test questions correct |
|---|---|---|---|---|
| Supervised | 22 dev pairs | 0.80 → 0.03 | 62 s | base 2/27 → tuned 6/27 (pass) |
| With DPO term | 24 pairs, 2 with a rejected answer | 0.81 → 0.12 | 57 s | base 2/27 → tuned 3/27 (pass) |

22 examples is below the default minimum of 50; these runs used `--force` to exercise the pipeline. Training the
7B model needs about 9 GB of free GPU memory, so the model server must be stopped first.
