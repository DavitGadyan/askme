"""Fine-tuning from feedback: LoRA on the local Qwen model, gated by an eval before the adapter is used.

Heavy packages (torch, transformers, peft) live in their own venv under ~/.yoda/runtimes/train so yoda itself
stays small. Training is only offered with an NVIDIA GPU; without one, `yoda feedback export` still writes the
dataset.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import duckdb

from yoda.agent.guard import GuardError
from yoda.config import yoda_home

PACKAGES = ["torch", "transformers>=4.45", "peft>=0.13", "accelerate", "bitsandbytes", "sentencepiece"]
ADAPTER_NAME = "yoda-ft"


def venv_dir() -> Path:
    return yoda_home() / "runtimes" / "train"


def python_exe() -> Path:
    return venv_dir() / "bin" / "python"


def adapters_dir() -> Path:
    return yoda_home() / "adapters"


def is_installed() -> bool:
    return python_exe().exists()


def install_commands() -> list[list[str]]:
    return [["uv", "venv", "--python", "3.12", str(venv_dir())],
            ["uv", "pip", "install", "--python", str(python_exe()), *PACKAGES]]


def install(console) -> None:
    if shutil.which("uv") is None:
        raise RuntimeError("uv is required to create the training environment (https://docs.astral.sh/uv/)")
    for cmd in install_commands():
        console.print(f"[dim]$ {' '.join(cmd)}[/]")
        subprocess.run(cmd, check=True)


def base_repo(spec) -> str:
    """The full-precision Hugging Face repo to train on (AWQ/GGUF repos are inference-only)."""
    repo = spec.hf
    for suffix in ("-AWQ", "-GPTQ-Int4", "-GPTQ-Int8", "-GGUF"):
        if repo.endswith(suffix):
            repo = repo[: -len(suffix)]
    return repo


def free_vram_gb() -> float | None:
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetMemoryInfo(h).free / 2**30
    except Exception:  # noqa: BLE001 - no NVIDIA GPU or driver
        return None


def needed_vram_gb(params_b: float, four_bit: bool) -> float:
    """Rough memory for LoRA training with 3k-token prompts: weights plus activations and gradients."""
    weights = params_b * (0.75 if four_bit else 2.1)
    return round(weights + 1.5 + params_b * 0.6, 1)


def list_adapters() -> list[dict]:
    out = []
    root = adapters_dir()
    if root.exists():
        for d in sorted(root.iterdir()):
            meta = d / "yoda_meta.json"
            if meta.exists():
                try:
                    out.append({"name": d.name, "path": str(d), **json.loads(meta.read_text())})
                except json.JSONDecodeError:
                    pass
    return out


def status(session) -> dict:
    from yoda.learn.dataset import build

    sft, dpo = build(session) if session.feedback is not None else ([], [])
    cfg = session.settings.learn
    free = free_vram_gb()
    return {"installed": is_installed(), "examples": len(sft), "preference_pairs": len(dpo),
            "min_examples": cfg.min_train_examples, "ready": len(sft) >= cfg.min_train_examples,
            "gpu_free_gb": None if free is None else round(free, 1), "adapters": list_adapters(),
            "active": cfg.adapter}


# ---- eval gate -----------------------------------------------------------------------------------------
def gate_cases(session, holdout_every: int = 5) -> tuple[list[dict], set[str]]:
    """Held-out questions the adapter must not get worse on.

    Demo test-split cases (when the demo data is loaded) plus every Nth verified example of the user's own.
    Returns the cases and the held-out example questions, which are removed from the training data.
    """
    from yoda.evals.runner import load_cases
    from yoda.learn.dataset import build_prompt

    cases: list[dict] = []
    held: set[str] = set()
    for c in load_cases("demo"):
        if c.split != "test":
            continue
        try:
            session.query(c.sql)
        except (GuardError, duckdb.Error):
            continue  # demo tables are not in this workspace
        cases.append({"id": c.id, "question": c.question, "sql": c.sql})
    store = session.feedback
    if store is not None:
        mine = [e for e in store.examples("verified") if not (e.get("source") or "").startswith("eval")]
        for i, ex in enumerate(reversed(mine)):
            if i % holdout_every == holdout_every - 1:
                cases.append({"id": f"example-{ex['id']}", "question": ex["question"], "sql": ex["sql"]})
                held.add(ex["question"])
    for c in cases:
        c["prompt"] = [{"role": "user", "content": build_prompt(session, c["question"])}]
    return cases, held


def score_gate(session, cases: list[dict], outputs: list[dict]) -> dict:
    """Run the base and tuned SQL for every gate case through the guarded session and compare with gold."""
    from yoda.agent.fastpath import extract_sql
    from yoda.evals.score import frames_match

    by_id = {o["id"]: o for o in outputs}
    base = tuned = 0
    detail = []
    for c in cases:
        o = by_id.get(c["id"])
        if o is None:
            continue
        gold = session.query(c["sql"]).df
        ok = {}
        for which in ("base", "tuned"):
            try:
                ok[which] = frames_match(session.query(extract_sql(o[which])).df, gold)
            except (GuardError, duckdb.Error):
                ok[which] = False
        base += ok["base"]
        tuned += ok["tuned"]
        detail.append({"id": c["id"], **ok})
    n = len(detail)
    return {"cases": n, "base": base, "tuned": tuned, "passed": n > 0 and tuned >= base, "detail": detail}


# ---- run -----------------------------------------------------------------------------------------------
def prepare(session, work: Path) -> dict:
    """Write the training files (minus held-out examples) and the gate prompts."""
    from yoda.learn.dataset import build

    work.mkdir(parents=True, exist_ok=True)
    cases, held = gate_cases(session)
    sft, dpo = build(session)

    def question_of(row_messages) -> str:
        return row_messages[0]["content"].rsplit("Question:", 1)[-1].strip()

    sft = [r for r in sft if question_of(r["messages"]) not in held]
    dpo = [r for r in dpo if question_of(r["prompt"]) not in held]
    for name, rows in (("sft", sft), ("dpo", dpo), ("gate", [{"id": c["id"], "prompt": c["prompt"]} for c in cases])):
        with (work / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"sft": len(sft), "dpo": len(dpo), "gate": cases, "work": work}


def command(base: str, work: Path, out: Path, *, epochs: float, four_bit: bool, rank: int = 16) -> list[str]:
    script = Path(__file__).with_name("train_script.py")
    cmd = [str(python_exe()), str(script), "--base", base, "--sft", str(work / "sft.jsonl"),
           "--dpo", str(work / "dpo.jsonl"), "--gate", str(work / "gate.jsonl"), "--out", str(out),
           "--epochs", str(epochs), "--rank", str(rank)]
    return cmd + (["--four-bit"] if four_bit else [])


def run(session, spec, console, *, base: str | None = None, epochs: float = 3, force: bool = False,
        four_bit: bool | None = None) -> dict:
    """Train an adapter, score it against the base model on held-out questions, and record the verdict."""
    if not is_installed():
        raise RuntimeError("training environment not installed: run `yoda train setup`")
    base = base or base_repo(spec)
    cfg = session.settings.learn
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    work = session.ws.datasets_dir / f"train-{stamp}"
    data = prepare(session, work)
    if data["sft"] < cfg.min_train_examples and not force:
        raise RuntimeError(f"only {data['sft']} training example(s); at least {cfg.min_train_examples} are needed "
                           f"for fine-tuning to help rather than hurt. Keep rating answers (👍 / corrections), "
                           f"or pass --force to try anyway.")
    if four_bit is None:
        four_bit = spec.params_b >= 3
    need, free = needed_vram_gb(spec.params_b, four_bit), free_vram_gb()
    if free is None:
        raise RuntimeError("no NVIDIA GPU found: fine-tuning needs one. `yoda feedback export` still writes the data.")
    if free < need and not force:
        raise RuntimeError(f"about {need} GB of free GPU memory is needed to train {base}, but only {free:.1f} GB "
                           f"is free. Stop the model server first (`yoda stop`), or train a smaller model with --base.")
    out = adapters_dir() / f"{spec.id}-{stamp}"
    cmd = command(base, work, out, epochs=epochs, four_bit=four_bit)
    console.print(f"[dim]{data['sft']} example(s), {data['dpo']} preference pair(s), {len(data['gate'])} gate "
                  f"question(s) · base {base}[/]")
    console.print(f"[dim]$ {' '.join(cmd)}[/]")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-15:]
        if line.startswith(("step ", "DONE")):
            console.print(f"  [dim]{line[:150]}[/]")
    if proc.wait() != 0:
        raise RuntimeError("training failed:\n" + "\n".join(tail))
    meta = json.loads((out / "train_meta.json").read_text())
    gate_out = out / "gate_out.jsonl"
    outputs = [json.loads(x) for x in gate_out.read_text().splitlines()] if gate_out.exists() else []
    gate = score_gate(session, data["gate"], outputs)
    meta.update({"model": spec.id, "created": stamp, "gate": {k: v for k, v in gate.items() if k != "detail"},
                 "gate_detail": gate["detail"]})
    (out / "yoda_meta.json").write_text(json.dumps(meta, indent=1))
    return {"name": out.name, "path": str(out), **meta}


def serve_flags(adapter_path: str) -> list[str]:
    return ["--enable-lora", "--lora-modules", f"{ADAPTER_NAME}={adapter_path}"]


def find_adapter(name: str) -> dict | None:
    """Exact name, or the newest adapter whose name contains `name`."""
    found = list_adapters()
    for a in found:
        if a["name"] == name:
            return a
    partial = [a for a in found if name in a["name"]]
    return partial[-1] if partial else None


if __name__ == "__main__":  # pragma: no cover
    sys.exit("use `yoda train …`")
