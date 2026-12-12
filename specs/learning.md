# Learning from feedback

yoda improves from its users in three ways, from immediate and cheap to slow and heavy:

1. **Example bank** (in-context learning): approved and corrected queries are shown to the model for similar
   questions. Works on any laptop, takes effect on the next question.
2. **Behaviour signals**: what users do with answers re-ranks tables and suggestions and sets display defaults.
3. **Fine-tuning** (`yoda train`): LoRA training of the local Qwen model on the collected feedback, on an NVIDIA
   GPU, gated by an eval. This is the part that changes model weights from human feedback.

All of it is stored in `.yoda/feedback.sqlite` (`learn/store.py`). It holds questions, SQL, ratings and events:
never rows from the user's data. Nothing leaves the machine.

## Explicit feedback

| Action | Web UI | REPL | CLI | Effect |
|---|---|---|---|---|
| Approve | 👍 Right | `/good` | `yoda feedback good` | question + SQL become a **verified** example |
| Reject | 👎 Wrong + reason | `/bad [reason]` | `yoda feedback bad` | the SQL is stored as rejected |
| Correct | "fix the SQL" editor | `/fix SELECT …` | `yoda feedback fix "…"` | the corrected SQL becomes a verified example; (corrected, rejected) becomes a preference pair |

A correction is run through `Session.query` first (read-only guard, then execution). Only a query that runs is
saved. Changing a rating replaces what the earlier rating created.

## Example bank (`learn/examples.py`)

For each question the closest verified examples (token-overlap similarity ≥ `learn.min_similarity`, 0.5 by
default and `learn.followup_similarity`, 0.75, inside a conversation; at most `learn.examples`) are added to the fast-path prompt and to the deep agent's question. Examples whose tables no
longer exist are skipped. `yoda feedback examples` and the Learning tab list them and allow removing one.

Rejected SQL is **not** shown to the model. In live tests Qwen 7B copied the query it was told to avoid; with only
the corrected example in the prompt it used the correction, including for a rephrased question. Rejected SQL is
kept for fine-tuning, and it is also kept out of the follow-up context of the next question.

## Behaviour signals (`learn/behavior.py`)

Events: `export`, `copy_sql`, `chart_open`, `sql_open`, `followup_click`, `suggestion_click`, `answer_shown`, and
`rephrase` (a similar question asked within two minutes of an unrated answer, a weak sign the answer missed).

They are used for:

- **table ranking**: schema search multiplies a table's relevance by up to `1 + learn.usage_boost`, based on how
  often the table answered questions well. It only reorders close matches.
- **suggestions**: the home screen shows the user's frequent and approved questions first, then verified
  examples, then starter questions built from the catalog. Clicked suggestions rise.
- **display defaults**: charts open automatically and SQL is shown expanded once the user usually opens them.
- **follow-up chips** under an answer, from the columns of the tables it used.

Behaviour never creates a verified example. Only an explicit 👍 or correction does. "Reset personalisation"
(`yoda feedback reset`) forgets events and preferences and keeps ratings and examples.

## Training data (`learn/dataset.py`)

`yoda feedback export` writes two files to `.yoda/datasets/`:

- `sft.jsonl`: `{"messages": [user prompt, assistant SQL]}` for every verified example and training pair;
- `dpo.jsonl`: `{"prompt", "chosen", "rejected"}` for every correction.

The prompt is the one the fast path sends (schema cards, date ranges for the day the example was saved, the
question), without learned examples, so the adapter does not depend on them.

## Fine-tuning (`learn/train.py`, `learn/train_script.py`)

```
yoda train setup      # creates ~/.yoda/runtimes/train (torch, transformers, peft, bitsandbytes; about 6 GB)
yoda train status
yoda train run [--model ID] [--base HF_REPO] [--epochs 3] [--force]
yoda train use NAME   # only an adapter that passed its gate
yoda train rollback
```

- **Objective**: cross-entropy on the approved SQL, plus a DPO preference term when a rejected SQL exists:
  `L = CE(chosen) + λ·(−log σ(β·((logp(chosen) − logp(rejected)) − (ref(chosen) − ref(rejected)))))`, with `ref`
  from the frozen base model. LoRA rank 16 on attention and MLP projections; 4-bit loading for models of 3B and up.
- **Refusals**: fewer than `learn.min_train_examples` (50) examples, no NVIDIA GPU, or too little free GPU memory.
  `--force` overrides the first and the last.
- **Eval gate**: before training, the script answers held-out questions with the base model; after training, with
  the adapter. Held-out questions are the demo test split (when the demo data is loaded) plus every fifth verified
  example of the user's own, which are removed from the training data. yoda runs both sets of SQL through the
  guarded session and compares them with gold. The adapter is marked as passing only if it is at least as good as
  the base model, and `yoda train use` refuses one that failed.
- **Serving**: vLLM with `--enable-lora --lora-modules yoda-ft=<path>`. yoda adds the flags when it starts its own
  server; for a server the user runs, `yoda train use` prints them. Ollama/CPU setups cannot train; the export
  still works.

## Configuration (`[learn]`)

`enabled`, `examples` (3), `min_similarity` (0.5), `followup_similarity` (0.75), `usage_boost` (0.15),
`min_train_examples` (50), `adapter`.

The similarity threshold matters. With 0.25, loosely related examples misled Qwen 7B and the held-out test split
fell from 25/27 to 21/27; see `evals-results.md`.
