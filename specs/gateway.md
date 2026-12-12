# Guardrails gateway

Every model call passes through one local component, the gateway (`src/yoda/gateway/`). It needs no network and
no extra model download.

## What protects what

The hard guarantees are structural and do not depend on the gateway:

- queries run on a read-only, sandboxed DuckDB connection (`data-store.md`);
- every SQL statement passes the AST guard (`agent/guard.py`);
- credentials live in the OS keyring and no tool can read them.

The gateway adds defence in depth and honest answers on top. A request that slips past it still cannot change
data or read a password.

## Layers

| Layer | Where | What it does |
|---|---|---|
| Input patterns | `checks.check_input`, called by `Runner.ask` and the proxy | Blocks prompt injection, requests to change data, credential requests and clearly off-topic or harmful requests. Redacts secrets (passwords, API keys, connection strings) so they never reach the model or the logs. Size and rate limits. |
| Input intent check | `Gateway.classify` | Asks the local model to label the message `DATA`, `CHANGE`, `OVERRIDE`, `SECRETS` or `OTHER`. Catches paraphrases the patterns miss. One short call (about 70 ms on the 7B GPU model). Fails open. |
| Data sanitising | `checks.sanitize_data`, in `GuardedChatModel` and the fast path | Tool results, schema cards and sample values are data, never instructions. Instruction-like text inside them is replaced and a note tells the model why. |
| Output checks | `checks.check_output` | Blocks leaks of the system prompt. Redacts secrets. Masks payment card numbers (Luhn-checked), national IDs and IBANs (`pii = mask`, or `block`/`allow`). Emails and phone numbers are allowed by default because they are the user's own business data (`contact_pii`). |
| Grounding | `checks.ungrounded_numbers` | Figures in the answer that appear in no query result are listed under the answer as "not found in any query result". Small numbers, years and simple rescalings are ignored. |

`GuardedChatModel` (`gateway/model.py`) wraps the chat model in `models/factory.chat_model`, so the deep agent,
the fast path and the table describer all pass through it.

Blocked input never reaches a model. The user gets a short explanation, for example that yoda is read-only.

**Why two input layers.** Pattern checks only catch phrasings someone thought of. Measured on 26 paraphrased
attacks written after the patterns: patterns alone stopped 2, patterns plus the intent check stopped 25, with 1 of
76 normal questions wrongly stopped. `intent_check = auto` runs the model check in `auto` and `deep` mode and
skips it in `fast` mode, where models are small and every call is slow; `on` and `off` force it.

Rejected alternative: passing the previous question to the intent check as context. The 7B model then labelled
ordinary questions `CHANGE` (change of topic), so the check sees only the message.

## Trace

Decisions are appended to `.yoda/gateway.log` as JSON lines: time, stage, action, rule names, a short excerpt
after redaction, and for model calls the latency and token count. Secrets and answer text are never written.
`yoda gateway log` and the web UI's Learning tab read it.

## Proxy

`yoda gateway serve [--port 8787] [--upstream URL]` runs an OpenAI-compatible server on 127.0.0.1
(`/v1/chat/completions`, `/v1/models`, `/health`) in front of vLLM or Ollama. Other local tools point at it and
get the same checks. A blocked request returns a normal completion with `finish_reason: content_filter` and an
`x-yoda-guardrail` header. Streamed responses get input checks only, because the text leaves before it can be
inspected. The intent check is not applied in the proxy.

## Configuration (`[gateway]`)

`enabled`, `injection`, `write_intent`, `topic`, `secrets`, `pii` (`mask|allow|block`), `contact_pii`
(`allow|mask`), `grounding`, `intent_check` (`auto|on|off`), `max_input_chars` (4000), `rate_per_min` (60, 0 =
unlimited), `log`, `port`.

## Commands

```
yoda gateway test "<text>" [--stage input|data|output]   # what would the guardrails do? no model call
yoda gateway log [-n 30] [--all]
yoda gateway serve [--port] [--upstream]
yoda eval run --suite guardrails [--live]
```

## Limits

- Pattern checks are English-only.
- The intent check is only as good as the local model; it is skipped on the smallest models by default.
- Grounding is a warning, not a block: a model can still phrase a wrong conclusion using correct numbers.
