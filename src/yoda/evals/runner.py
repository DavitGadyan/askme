"""Run an eval suite through the same Runner the CLI uses and score every case."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from importlib import resources
from pathlib import Path

import duckdb
import yaml

from yoda.agent.guard import GuardError
from yoda.agent.runner import Runner
from yoda.agent.session import Session
from yoda.evals.score import answer_has_figures, frames_match


@dataclass
class Case:
    id: str
    question: str
    sql: str
    tags: list[str] = field(default_factory=list)
    split: str = "dev"
    ordered: bool = False
    answer_tolerance: float | None = None
    setup: str | None = None  # a question asked first in the same conversation (tests follow-ups)


@dataclass
class CaseResult:
    id: str
    question: str
    tags: list[str]
    split: str
    sql_ok: bool = False       # some successful query returned the gold result
    answer_ok: bool = False    # the answer text carries the gold figures
    passed: bool = False       # both
    mode: str = ""
    tool_calls: int = 0
    queries: int = 0
    seconds: float = 0.0
    pred_sql: str = ""
    gold_sql: str = ""
    answer: str = ""
    missing: list[str] = field(default_factory=list)
    error: str = ""


@dataclass
class EvalRun:
    suite: str
    mode: str
    model: str
    started: str
    results: list[CaseResult] = field(default_factory=list)
    label: str = ""

    def summary(self) -> dict:
        n = len(self.results) or 1
        return {
            "cases": len(self.results),
            "passed": sum(r.passed for r in self.results),
            "sql_ok": sum(r.sql_ok for r in self.results),
            "answer_ok": sum(r.answer_ok for r in self.results),
            "errors": sum(bool(r.error) for r in self.results),
            "fallbacks": sum((r.mode == "deep") if self.mode == "auto" else (r.mode not in (self.mode, "blocked"))
                             for r in self.results if r.mode),
            "blocked": sum(r.mode == "blocked" for r in self.results),
            "accuracy": round(sum(r.passed for r in self.results) / n, 3),
            "avg_seconds": round(sum(r.seconds for r in self.results) / n, 1),
        }

    def by_tag(self) -> dict[str, tuple[int, int]]:
        agg: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in self.results:
            for t in r.tags:
                agg[t][0] += r.passed
                agg[t][1] += 1
        return {t: (p, n) for t, (p, n) in sorted(agg.items())}

    def to_json(self) -> dict:
        return {"suite": self.suite, "mode": self.mode, "model": self.model, "started": self.started,
                "label": self.label, "summary": self.summary(),
                "by_tag": {t: {"passed": p, "cases": n} for t, (p, n) in self.by_tag().items()},
                "results": [asdict(r) for r in self.results]}


def load_cases(suite: str = "demo", path: Path | None = None) -> list[Case]:
    if path is None:
        text = resources.files("yoda.evals").joinpath(f"cases/{suite}.yaml").read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    return [Case(**c) for c in data.get("cases", [])]


def select_cases(cases: list[Case], *, split: str | None = None, tags: list[str] | None = None,
                 ids: list[str] | None = None, limit: int | None = None) -> list[Case]:
    out = [c for c in cases if (not split or split == "all" or c.split == split)
           and (not tags or set(tags) & set(c.tags)) and (not ids or c.id in ids)]
    return out[:limit] if limit else out


def run_case(session: Session, model, case: Case, mode: str, *, examples: bool = True) -> CaseResult:
    res = CaseResult(case.id, case.question, case.tags, case.split, gold_sql=" ".join(case.sql.split()))
    try:
        gold = session.query(case.sql).df
    except (GuardError, duckdb.Error) as e:
        res.error = f"gold SQL failed: {str(e).splitlines()[0][:200]}"
        return res
    start = len(session.queries)
    runner = Runner(session, model, mode)
    runner.use_examples = examples  # False measures the model without the learned example bank
    runner.record = False           # eval questions must not pollute the user's history or behaviour signals
    try:
        if case.setup:
            runner.ask(case.setup)
            start = len(session.queries)
    except Exception:  # noqa: BLE001 - the scored question still runs
        pass
    t0 = time.time()
    try:
        out = runner.ask(case.question)
    except Exception as e:  # noqa: BLE001 - a crash is a failed case, not a failed run
        res.error = f"{type(e).__name__}: {str(e)[:200]}"
        res.seconds = round(time.time() - t0, 1)
        return res
    res.seconds = round(time.time() - t0, 1)
    preds = session.queries[start:]
    res.mode, res.tool_calls, res.queries, res.answer = out.mode, out.tool_calls, len(preds), out.text[:1500]
    if preds:
        res.pred_sql = " ".join(preds[-1].sql.split())
    for q in reversed(preds):
        if frames_match(q.df, gold, ordered=case.ordered):
            res.sql_ok, res.pred_sql = True, " ".join(q.sql.split())
            break
    res.answer_ok, res.missing = answer_has_figures(out.text, gold, case.answer_tolerance)
    res.passed = res.sql_ok and res.answer_ok
    return res


def run_suite(session: Session, model, cases: list[Case], *, suite: str = "demo", mode: str = "deep",
              model_label: str = "", label: str = "", examples: bool = True,
              on_case: Callable[[CaseResult, int, int], None] | None = None) -> EvalRun:
    run = EvalRun(suite, mode, model_label, datetime.now().isoformat(timespec="seconds"), label=label)
    for i, case in enumerate(cases, 1):
        r = run_case(session, model, case, mode, examples=examples)
        run.results.append(r)
        if on_case:
            on_case(r, i, len(cases))
    return run


def save_run(run: EvalRun, evals_dir: Path) -> Path:
    evals_dir.mkdir(parents=True, exist_ok=True)
    stamp = run.started.replace(":", "").replace("-", "")
    name = f"{stamp}-{run.suite}-{run.mode}" + (f"-{run.label}" if run.label else "")
    path = evals_dir / f"{name}.json"
    path.write_text(json.dumps(run.to_json(), indent=1, default=str), encoding="utf-8")
    return path


def list_runs(evals_dir: Path) -> list[Path]:
    return sorted(evals_dir.glob("*.json")) if evals_dir.exists() else []


def load_run(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def find_run(evals_dir: Path, ref: str | None) -> Path | None:
    """`ref` is a path, a file-name fragment, or None/'last' for the newest run."""
    runs = list_runs(evals_dir)
    if not ref or ref == "last":
        return runs[-1] if runs else None
    if Path(ref).exists():
        return Path(ref)
    hits = [p for p in runs if ref in p.name]
    return hits[-1] if hits else None
