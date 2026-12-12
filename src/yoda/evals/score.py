"""Scoring for evals: execution match between result sets, and whether the answer text carries the figures."""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

import pandas as pd

MONTH = re.compile(r"^\d{4}-\d{2}$")
ISO_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}")
NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def _round(f: float, places: int) -> float:
    """Round half up (like SQL round()), not Python's banker's rounding."""
    try:
        r = float(Decimal(repr(f)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))
    except InvalidOperation:
        r = round(f, places)
    return 0.0 if r == 0 else r


def canon(v, places: int = 2):
    """A comparable form of one cell: numbers rounded, dates as ISO days, text casefolded."""
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) or hasattr(v, "__float__") and not isinstance(v, str):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return str(v)
        if math.isnan(f):
            return None
        return _round(f, places)
    if isinstance(v, (datetime, date, pd.Timestamp)):
        return str(v)[:10]
    s = str(v).strip()
    if ISO_DAY.match(s):
        return s[:10]
    return s.casefold()


def _variants(values: list) -> list[tuple]:
    """Alternative canonical forms of a column (dates may be compared at month precision)."""
    base = tuple(canon(v) for v in values)
    out = [base]
    strs = [b for b in base if isinstance(b, str)]
    if strs and all(ISO_DAY.match(s) or MONTH.match(s) for s in strs):
        out.append(tuple(b[:7] if isinstance(b, str) else b for b in base))
    nums = [b for b in base if isinstance(b, float)]
    if nums and len(nums) == len([b for b in base if b is not None]):
        for places in (1, 0):  # the model may round less than the gold query does; round the raw values
            out.append(tuple(canon(v, places) for v in values))
    return out


def frames_match(pred: pd.DataFrame, gold: pd.DataFrame, *, ordered: bool = False) -> bool:
    """True when every gold column maps to a distinct pred column and the projected rows are equal.

    Column names are ignored and extra pred columns are allowed. Row order is ignored unless `ordered`.
    """
    if pred is None or gold is None or len(pred) != len(gold):
        return False
    if gold.shape[1] == 0:
        return True
    if pred.shape[1] < gold.shape[1]:
        return False
    gold_cols = [_variants(gold.iloc[:, i].tolist()) for i in range(gold.shape[1])]
    pred_cols = [_variants(pred.iloc[:, j].tolist()) for j in range(pred.shape[1])]

    def key(col: tuple):
        return col if ordered else Counter(col)

    # candidates[i] = list of (pred index, gold variant, pred variant) that agree as columns
    candidates: list[list[tuple[int, tuple, tuple]]] = []
    for gvars in gold_cols:
        found = []
        for j, pvars in enumerate(pred_cols):
            hit = next(((g, p) for g in gvars for p in pvars if key(g) == key(p)), None)
            if hit:
                found.append((j, hit[0], hit[1]))
        if not found:
            return False
        candidates.append(found)
    for combo in itertools.islice(itertools.product(*candidates), 5000):
        if len({c[0] for c in combo}) != len(combo):
            continue
        g_rows = list(zip(*[c[1] for c in combo]))
        p_rows = list(zip(*[c[2] for c in combo]))
        if (g_rows == p_rows) if ordered else (Counter(g_rows) == Counter(p_rows)):
            return True
    return False


def numbers_in(text: str) -> list[float]:
    out = []
    for m in NUMBER.finditer(text or ""):
        try:
            out.append(float(m.group(0).replace(",", "")))
        except ValueError:
            pass
    return out


def _close(a: float, g: float, tol: float | None) -> bool:
    if tol is not None:
        return abs(a - g) <= tol
    if abs(a - g) <= max(0.006, 0.0005 * abs(g)):
        return True
    return float(round(g)) == a and abs(g) >= 100  # "15,734" quoted for 15734.10


def expected_figures(gold: pd.DataFrame, max_rows: int = 10) -> tuple[list[float], list[str]]:
    """The numbers and labels an answer should mention: all cells for small results, top rows otherwise."""
    head = gold.head(max_rows if len(gold) <= max_rows else 3)
    nums: list[float] = []
    labels: list[str] = []
    for col in head.columns:
        for v in head[col].tolist():
            c = canon(v, 4)
            if isinstance(c, float):
                nums.append(c)
            elif isinstance(c, str) and not ISO_DAY.match(c) and not MONTH.match(c):
                labels.append(c)
    return nums, labels


def answer_has_figures(text: str, gold: pd.DataFrame, tol: float | None = None) -> tuple[bool, list[str]]:
    """Check the answer text mentions the gold figures. Returns (ok, missing)."""
    nums, labels = expected_figures(gold)
    found = numbers_in(text)
    low = (text or "").casefold()
    zero_words = re.search(r"\b(no|none|zero|nobody)\b", low) is not None
    missing = [f"{g:g}" for g in nums
               if not any(_close(a, g, tol) for a in found) and not (g == 0 and zero_words)]
    missing += [lab for lab in labels if lab not in low]
    return not missing, missing
