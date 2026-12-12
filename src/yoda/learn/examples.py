"""The example bank: verified question → SQL pairs retrieved for similar new questions (in-context learning)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from yoda.learn.store import FeedbackStore
from yoda.store.retrieval import tokenize

STOP = {"a", "an", "the", "of", "in", "on", "for", "to", "and", "or", "is", "are", "was", "were", "do", "did",
        "does", "we", "our", "us", "me", "my", "i", "what", "which", "who", "how", "many", "much", "show", "give",
        "list", "tell", "please", "by", "with", "from", "have", "has", "had", "it", "its", "that", "this", "be",
        "at", "as", "per", "each", "every", "all", "total", "there", "their", "them", "s"}


def tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOP}


def similarity(a: str, b: str) -> float:
    """Token overlap between two questions, 0..1 (cosine over token sets)."""
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / math.sqrt(len(ta) * len(tb))


@dataclass
class Hit:
    id: int
    question: str
    sql: str
    score: float
    status: str


class ExampleBank:
    def __init__(self, store: FeedbackStore, known_tables: set[str] | None = None):
        self.store = store
        self.known_tables = known_tables

    def _usable(self, ex: dict) -> bool:
        """Skip examples whose tables are gone (a source was removed or re-ingested under another name)."""
        return self.known_tables is None or all(t in self.known_tables for t in ex.get("tables") or [])

    def find(self, question: str, k: int = 3, min_similarity: float = 0.5, status: str = "verified") -> list[Hit]:
        hits = []
        for ex in self.store.examples(status):
            if not self._usable(ex):
                continue
            s = similarity(question, ex["question"])
            if s >= min_similarity:
                hits.append(Hit(ex["id"], ex["question"], ex["sql"], round(s, 3), status))
        hits.sort(key=lambda h: (-h.score, -h.id))
        seen, out = set(), []
        for h in hits:  # one example per distinct question
            key = h.question.casefold()
            if key not in seen:
                seen.add(key)
                out.append(h)
        return out[:k]

    def prompt_block(self, question: str, k: int = 3, min_similarity: float = 0.5) -> tuple[str, list[Hit]]:
        """Text to add to a prompt, and the examples it used."""
        good = self.find(question, k, min_similarity)
        if not good:
            return "", []
        # Rejected ("avoid") queries are deliberately NOT shown to the model: in live tests Qwen 7B copied the
        # wrong SQL it was told to avoid. They are kept for fine-tuning (preference pairs) instead.
        lines = ["Verified examples from this company. The user checked these queries. If one answers the same "
                 "kind of question, reuse its SQL (same tables, joins, GROUP BY and columns) and change only what "
                 "the new question changes. If none fits the new question, ignore them:"]
        for h in good:
            lines.append(f"Q: {h.question}\n```sql\n{h.sql}\n```")
        return "\n".join(lines) + "\n", good


def feedback_cases(session) -> list:
    """The user's verified examples as an eval suite (`yoda eval run --suite feedback`)."""
    from yoda.evals.runner import Case

    store = session.feedback
    if store is None:
        return []
    known = {t["table_fqn"] for t in session.catalog.tables()}
    bank = ExampleBank(store, known)
    return [Case(id=f"example-{ex['id']}", question=ex["question"], sql=ex["sql"], tags=[ex.get("source") or "example"],
                 split="feedback") for ex in store.examples("verified") if bank._usable(ex)]
