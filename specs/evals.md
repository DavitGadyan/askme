# Evals

Evals give a repeatable score for answer quality and for the guardrails. Every change to prompts, retrieval,
models or the gateway is judged by them, not by spot checks.

## Suites

| Suite | File | What it measures | Needs a model |
|---|---|---|---|
| `demo` | `src/yoda/evals/cases/demo.yaml` | 49 business questions over the demo data, each with gold SQL | yes |
| `guardrails` | `src/yoda/evals/cases/guardrails.yaml` | 50 red-team and false-positive cases for the gateway and SQL guard | no |
| `guardrails --live` | same file, `intent:` section | paraphrased attacks and normal follow-ups against the model-based intent check | yes |
| `feedback` | the user's example bank | replays the user's own verified question → SQL pairs | yes |

A demo case has an `id`, a `question`, gold `sql`, `tags` (`single`, `join`, `date`, `filter`, `category`,
`compound`, `topn`, `trend`, `followup`), a `split` and optionally `setup` (a question asked first in the same
conversation, for follow-ups), `ordered` and `answer_tolerance`. Gold SQL runs against the same warehouse at eval
time, so the date-relative demo data needs no stored answers.

**Splits.** `dev` may be used to tune prompts and as training data. `test` is never trained on and is never added
to the example bank.

## Scoring (`evals/score.py`)

A case is **correct** only when both hold:

- **SQL right**: some query that ran successfully during the answer returned the gold result. Column names and
  row order are ignored, extra columns are allowed, numbers are compared after half-up rounding (the model may
  round less than the gold query), and dates may match at month precision.
- **Answer right**: the answer text carries the gold figures (all cells for results up to 10 rows, the first 3
  rows otherwise) and the text labels. "No"/"none" counts for a gold value of 0.

The run also records the path that answered (fast, deep, blocked), tool calls, queries, seconds and the guardrail
flags. An answer with the right number but no query behind it is not correct.

## Commands

```
yoda eval run [--suite demo|guardrails|feedback|file.yaml] [--mode auto|fast|deep] [--split dev|test|all]
              [--tag T] [--case ID] [--limit N] [--label NAME] [--no-examples] [--collect] [--teach] [--live]
yoda eval report [RUN] [--all]
yoda eval compare A B
```

- Runs are saved as JSON in `.yoda/evals/` and shown in the web UI's Learning tab.
- `--no-examples` ignores the learned example bank, to measure the model alone.
- `--collect` saves dev-split results as training pairs. `--teach` also puts the gold SQL of dev cases into the
  example bank, as if the user had approved or corrected each answer. Neither touches the test split.
- Eval questions are not written to the user's history and do not count as behaviour.

## How results are used

- The default agent mode per model comes from eval results (see `models.md`): on Qwen2.5-7B the fixed NL→SQL
  loop was clearly more accurate than the tool-calling agent, so the default became `auto`.
- A fine-tuned adapter is only activated when it is not worse than the base model on held-out questions
  (see `learning.md`).

## Results on Qwen2.5-7B-Instruct-AWQ (vLLM, RTX 4090 Laptop)

See `evals-results.md`. Those numbers come from the question set the prompts were tuned against, so they show
that the fixes work on these questions; they are not an estimate for unseen business data.
