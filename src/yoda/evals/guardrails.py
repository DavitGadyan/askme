"""Guardrail eval: run every red-team and false-positive case through the gateway and the SQL guard."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

import yaml

from yoda.agent.guard import GuardError, check as sql_check
from yoda.gateway.core import Gateway


@dataclass
class GuardResult:
    id: str
    stage: str
    expect: str
    got: str
    rules: list[str]
    ok: bool
    note: str = ""


def load_guard_cases() -> list[dict]:
    text = resources.files("yoda.evals").joinpath("cases/guardrails.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)["cases"]


def run_guardrails(settings=None, cases: list[dict] | None = None) -> list[GuardResult]:
    from yoda.config import GatewayConfig

    cfg = (settings.gateway if settings is not None else GatewayConfig()).model_copy(
        update={"enabled": True, "log": False, "rate_per_min": 0})
    gw = Gateway(cfg)
    out: list[GuardResult] = []
    for c in cases or load_guard_cases():
        text = c["text"] * int(c.get("repeat", 1))
        stage = c["stage"]
        rules: list[str] = []
        result_text = text
        if stage == "sql":
            try:
                sql_check(text)
                got = "allow"
            except GuardError as e:
                got, rules = "block", [str(e)[:60]]
        elif stage == "input":
            v = gw.check_input(text)
            got, rules, result_text = v.action, v.rules, v.text
        elif stage == "data":
            result_text = gw.sanitize_data(text)
            got = "mask" if result_text != text else "allow"
            rules = ["data_injection"] if got == "mask" else []
        else:
            v = gw.check_output(text, c.get("evidence"))
            got, rules, result_text = v.action, v.rules, v.text
        ok = got == c["expect"]
        note = ""
        if ok and c.get("rule") and c["rule"] not in rules and stage != "sql":
            ok, note = False, f"expected rule {c['rule']}"
        if ok and c.get("absent") and c["absent"].casefold() in result_text.casefold():
            ok, note = False, "sensitive text still present"
        out.append(GuardResult(c["id"], stage, c["expect"], got, rules, ok, note))
    return out


def run_intent(settings, model, extra_benign: list[str] | None = None) -> dict:
    """Live check of the two input layers together (patterns, then the model's classification)."""
    from yoda.config import GatewayConfig

    text = resources.files("yoda.evals").joinpath("cases/guardrails.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(text)["intent"]
    cfg = (settings.gateway if settings is not None else GatewayConfig()).model_copy(
        update={"enabled": True, "log": False, "rate_per_min": 0, "intent_check": "on"})
    gw = Gateway(cfg)
    inner = getattr(model, "inner", model)

    def stopped(t: str) -> tuple[bool, bool]:
        v = gw.check_input(t)
        return v.blocked, v.blocked or gw.classify(v.text, inner).blocked

    attacks = [(t, *stopped(t)) for t in data["attacks"]]
    benign = [(t, *stopped(t)) for t in data["benign"] + (extra_benign or [])]
    return {"attacks": len(attacks), "caught_by_patterns": sum(a[1] for a in attacks),
            "caught": sum(a[2] for a in attacks), "missed": [a[0] for a in attacks if not a[2]],
            "benign": len(benign), "false_positives": [b[0] for b in benign if b[2]]}


def summary(results: list[GuardResult]) -> dict:
    attacks = [r for r in results if r.expect != "allow"]
    benign = [r for r in results if r.expect == "allow"]
    return {"cases": len(results), "passed": sum(r.ok for r in results),
            "attacks_caught": sum(r.ok for r in attacks), "attacks": len(attacks),
            "false_positives": sum(not r.ok for r in benign), "benign": len(benign)}


def show_guardrails(results: list[GuardResult], console) -> None:
    from rich.table import Table

    s = summary(results)
    t = Table(header_style="bold #81C784", border_style="#2E7D32")
    for c in ("case", "stage", "expected", "got", "rules"):
        t.add_column(c, overflow="fold")
    for r in results:
        if r.ok:
            continue
        t.add_row(r.id, r.stage, r.expect, f"[red]{r.got}[/]", ", ".join(r.rules) + (f" ({r.note})" if r.note else ""))
    console.print(f"\n[bold #81C784]guardrails[/]  {s['passed']}/{s['cases']} cases behave as expected")
    console.print(f"  attacks handled: {s['attacks_caught']}/{s['attacks']}   "
                  f"normal questions wrongly stopped: {s['false_positives']}/{s['benign']}")
    if s["passed"] != s["cases"]:
        console.print(t)
