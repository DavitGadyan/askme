"""Stand-alone LoRA fine-tuning script. Runs inside the training venv (torch, transformers, peft), not inside yoda.

Objective per example: cross-entropy on the approved SQL, plus a DPO preference term when a rejected SQL exists:
    L = CE(chosen) + lam * -logsigmoid(beta * ((logp(chosen) - logp(rejected)) - (ref(chosen) - ref(rejected))))
where `ref` is the frozen base model. After training it can answer a set of held-out prompts with the base model
and with the adapter, so yoda can score both and decide whether the adapter is safe to use.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path


def read_jsonl(path):
    if not path or not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--sft")
    ap.add_argument("--dpo")
    ap.add_argument("--gate")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.base)
    kw = {"torch_dtype": torch.bfloat16 if dev == "cuda" else torch.float32}
    if a.four_bit and dev == "cuda":
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
        kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(a.base, **kw)
    if "device_map" not in kw:
        model.to(dev)
    model.config.use_cache = False

    def encode(messages, completion):
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        p = tok(prompt, add_special_tokens=False)["input_ids"][-(a.max_len - 400):]
        c = tok(completion + tok.eos_token, add_special_tokens=False)["input_ids"][:400]
        ids = torch.tensor([p + c], device=dev)
        labels = torch.tensor([[-100] * len(p) + c], device=dev)
        return ids, labels

    def logp(m, ids, labels):
        """Sum of log-probabilities of the completion tokens, and the mean cross-entropy.

        Only the completion positions go through the output layer: with 3k-token prompts and a 150k vocabulary,
        full-sequence logits alone would need about 2 GB.
        """
        base = m.get_base_model() if hasattr(m, "get_base_model") else m
        hidden = base.model(input_ids=ids).last_hidden_state
        first = int((labels[0] != -100).nonzero()[0])
        logits = base.lm_head(hidden[:, first - 1:-1]).float()
        tgt = labels[:, first:]
        lp = torch.log_softmax(logits, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        total = lp.sum()
        return total, -total / tgt.numel()

    # preference pairs first (they carry more signal), then supervised-only rows not already covered
    dpo = read_jsonl(a.dpo)
    seen = {(json.dumps(r["prompt"]), r["chosen"]) for r in dpo}
    items = [{"messages": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in dpo]
    for r in read_jsonl(a.sft):
        msgs, completion = r["messages"][:-1], r["messages"][-1]["content"]
        if (json.dumps(msgs), completion) not in seen:
            items.append({"messages": msgs, "chosen": completion, "rejected": None})
    if not items:
        raise SystemExit("no training data")

    # reference log-probabilities from the frozen base model, before the adapter exists
    model.eval()
    with torch.no_grad():
        for it in items:
            if it["rejected"]:
                it["ref"] = (logp(model, *encode(it["messages"], it["chosen"]))[0]
                             - logp(model, *encode(it["messages"], it["rejected"]))[0]).item()

    gate = read_jsonl(a.gate)

    def generate(m, prompt_messages):
        text = tok.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).to(dev)
        with torch.no_grad():
            o = m.generate(**ids, max_new_tokens=400, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    model.config.use_cache = True
    base_out = {g["id"]: generate(model, g["prompt"]) for g in gate}
    model.config.use_cache = False
    if dev == "cuda":
        torch.cuda.empty_cache()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = max(1, math.ceil(len(items) * a.epochs))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps // 10))
                                              * max(0.05, 1 - s / steps))
    model.train()
    t0, step, log = time.time(), 0, []
    order: list[int] = []
    while step < steps:
        if not order:
            order = list(range(len(items)))
            random.shuffle(order)
        it = items[order.pop()]
        lp_c, ce = logp(model, *encode(it["messages"], it["chosen"]))
        loss = ce
        pref = None
        if it["rejected"]:
            lp_r, _ = logp(model, *encode(it["messages"], it["rejected"]))
            pref = -F.logsigmoid(a.beta * ((lp_c - lp_r) - it["ref"]))
            loss = ce + a.lam * pref
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        log.append({"step": step, "loss": round(loss.item(), 4), "ce": round(ce.item(), 4),
                    "pref": None if pref is None else round(pref.item(), 4)})
        if step % 10 == 0 or step == steps:
            recent = log[-10:]
            print(f"step {step}/{steps} loss {sum(r['loss'] for r in recent) / len(recent):.4f} "
                  f"ce {sum(r['ce'] for r in recent) / len(recent):.4f} ({time.time() - t0:.0f}s)", flush=True)

    model.eval()
    model.config.use_cache = True
    tuned_out = {g["id"]: generate(model, g["prompt"]) for g in gate}
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    if gate:
        with (out / "gate_out.jsonl").open("w", encoding="utf-8") as f:
            for g in gate:
                f.write(json.dumps({"id": g["id"], "base": base_out[g["id"]], "tuned": tuned_out[g["id"]]}) + "\n")
    first, last = log[: max(1, len(log) // 10)], log[-max(1, len(log) // 10):]
    meta = {"base": a.base, "examples": len(items), "preference_pairs": len(dpo), "steps": steps,
            "epochs": a.epochs, "rank": a.rank, "four_bit": bool(a.four_bit), "seconds": round(time.time() - t0),
            "loss_start": round(sum(r["loss"] for r in first) / len(first), 4),
            "loss_end": round(sum(r["loss"] for r in last) / len(last), 4)}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print("DONE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
