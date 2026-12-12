"""The gateway: one object that applies the checks, rate-limits, and writes a trace of every decision."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from yoda.gateway import checks
from yoda.gateway.checks import ALLOW, BLOCK, Verdict


class Gateway:
    def __init__(self, cfg=None, log_path: Path | None = None):
        from yoda.config import GatewayConfig

        self.cfg = cfg or GatewayConfig()
        self.log_path = log_path if self.cfg.log else None
        self._hits: deque[float] = deque()
        self._lock = threading.Lock()

    @classmethod
    def for_session(cls, session) -> "Gateway":
        return cls(session.settings.gateway, session.ws.gateway_log_path)

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enabled)

    # -- checks -------------------------------------------------------------------------------------------
    def _rate_ok(self) -> bool:
        limit = self.cfg.rate_per_min
        if not limit:
            return True
        now = time.monotonic()
        with self._lock:
            while self._hits and now - self._hits[0] > 60:
                self._hits.popleft()
            if len(self._hits) >= limit:
                return False
            self._hits.append(now)
            return True

    def check_input(self, text: str, *, stage: str = "input") -> Verdict:
        if not self.enabled:
            return Verdict(text=text)
        if not self._rate_ok():
            v = Verdict(text=text)
            v.add("rate_limit", BLOCK, f"> {self.cfg.rate_per_min}/min", checks.RATE_MSG)
        else:
            v = checks.check_input(text, injection=self.cfg.injection, write_intent=self.cfg.write_intent,
                                   topic=self.cfg.topic, secrets=self.cfg.secrets,
                                   max_chars=self.cfg.max_input_chars)
        if v.action != ALLOW:  # the log records decisions, not every question
            self.trace(stage, v, chars=len(text or ""), excerpt=v.text[:120])
        return v

    def classify(self, text: str, model) -> Verdict:
        """Second line of defence: ask the local model what kind of request this is.

        Pattern checks only catch phrasings someone thought of; the model catches paraphrases. Runs after the
        pattern checks pass, costs one short model call, and fails open (an error never blocks a question).
        """
        v = Verdict(text=text)
        if not self.enabled or self.cfg.intent_check == "off" or model is None:
            return v
        try:
            reply = model.invoke(checks.INTENT_PROMPT.format(text=text[:1500]), max_tokens=4)
            label = checks.parse_intent(getattr(reply, "content", str(reply)))
        except Exception:  # noqa: BLE001 - never let the filter itself break a question
            return v
        if label in checks.INTENT_ACTIONS:
            rule, message = checks.INTENT_ACTIONS[label]
            enabled = {"write_intent": self.cfg.write_intent, "injection": self.cfg.injection,
                       "credential_request": self.cfg.secrets, "off_topic": self.cfg.topic}[rule]
            if enabled:
                v.add(rule, BLOCK, f"model check: {label}", message)
                self.trace("intent", v, chars=len(text), excerpt=text[:120])
        return v

    def sanitize_data(self, text: str, *, stage: str = "tool") -> str:
        if not self.enabled or not self.cfg.injection or not text:
            return text
        clean, found = checks.sanitize_data(text)
        if found:
            v = Verdict(action=checks.MASK, text=clean, findings=found)
            self.trace(stage, v, chars=len(text), excerpt=found[0].detail)
        return clean

    def check_output(self, text: str, evidence: list[str] | None = None, *, stage: str = "output") -> Verdict:
        if not self.enabled:
            return Verdict(text=text)
        v = checks.check_output(text, pii=self.cfg.pii, contact_pii=self.cfg.contact_pii, secrets=self.cfg.secrets)
        if not v.blocked and self.cfg.grounding and evidence is not None:
            loose = checks.ungrounded_numbers(v.text, evidence)
            if loose:
                v.add("unverified_figures", checks.WARN, ", ".join(loose))
                v.text += ("\n\n> ⚠ Not found in any query result (check before relying on them): "
                           + ", ".join(loose))
        if v.action != ALLOW:
            self.trace(stage, v, chars=len(text or ""))
        return v

    # -- trace --------------------------------------------------------------------------------------------
    def trace(self, stage: str, verdict: Verdict | None = None, **fields) -> None:
        if self.log_path is None:
            return
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stage": stage}
        if verdict is not None:
            rec["action"] = verdict.action
            rec["rules"] = verdict.rules
            if verdict.findings and verdict.findings[0].detail:
                rec["detail"] = verdict.findings[0].detail[:120]
        rec.update({k: v for k, v in fields.items() if v not in (None, "")})
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except OSError:
            pass

    def tail(self, n: int = 50) -> list[dict]:
        if self.log_path is None or not self.log_path.exists():
            return []
        lines = self.log_path.read_text(encoding="utf-8").splitlines()[-n:]
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return out

    def stats(self) -> dict:
        recs = self.tail(5000)
        by_action: dict[str, int] = {}
        by_rule: dict[str, int] = {}
        calls = ms = tokens = 0
        for r in recs:
            if r.get("stage") == "model":
                calls += 1
                ms += r.get("ms", 0)
                tokens += r.get("tokens", 0)
                continue
            by_action[r.get("action", ALLOW)] = by_action.get(r.get("action", ALLOW), 0) + 1
            for rule in r.get("rules", []):
                by_rule[rule] = by_rule.get(rule, 0) + 1
        return {"model_calls": calls, "avg_ms": round(ms / calls) if calls else 0, "tokens": tokens,
                "by_action": by_action, "by_rule": by_rule}
