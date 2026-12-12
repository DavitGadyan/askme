"""Feedback store: what was asked, how it was rated, the verified example bank and behaviour events.

A separate SQLite file (`.yoda/feedback.sqlite`) so the web server and the REPL can write at the same time and
the warehouse stays read-only for queries. It holds questions, SQL and ratings: never row data from sources.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions(
  id INTEGER PRIMARY KEY, ts TEXT NOT NULL, source TEXT, question TEXT NOT NULL, answer TEXT, sql TEXT,
  tables TEXT, mode TEXT, model TEXT, seconds REAL, ok INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS feedback(
  id INTEGER PRIMARY KEY, interaction_id INTEGER NOT NULL UNIQUE, ts TEXT NOT NULL, rating INTEGER NOT NULL,
  reason TEXT, comment TEXT, corrected_sql TEXT);
CREATE TABLE IF NOT EXISTS examples(
  id INTEGER PRIMARY KEY, ts TEXT NOT NULL, question TEXT NOT NULL, sql TEXT NOT NULL, tables TEXT,
  status TEXT NOT NULL, source TEXT, interaction_id INTEGER, uses INTEGER DEFAULT 0,
  UNIQUE(question, sql, status));
CREATE TABLE IF NOT EXISTS pairs(
  id INTEGER PRIMARY KEY, ts TEXT NOT NULL, question TEXT NOT NULL, chosen TEXT NOT NULL, rejected TEXT,
  source TEXT, UNIQUE(question, chosen, rejected));
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY, ts TEXT NOT NULL, kind TEXT NOT NULL, interaction_id INTEGER, payload TEXT);
CREATE TABLE IF NOT EXISTS prefs(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS events_kind ON events(kind);
"""

REASONS = ("wrong numbers", "wrong table", "wrong filter", "wrong period", "unclear", "other")
# Implicit signals: what the user did with an answer. They re-rank; they never create verified examples.
EVENT_WEIGHT = {"export": 1.0, "copy_sql": 1.0, "chart_open": 0.5, "followup_click": 0.5, "sql_open": 0.0,
                "suggestion_click": 0.0, "rephrase": -1.0}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class FeedbackStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10)
        self._con.row_factory = sqlite3.Row
        with self._lock:
            self._con.execute("PRAGMA busy_timeout=10000")
            self._con.execute("PRAGMA journal_mode=WAL")
            self._con.executescript(SCHEMA)
            self._con.commit()

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._con.execute(sql, params)
            self._con.commit()
            return cur

    def _rows(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._con.execute(sql, params).fetchall()]

    # -- interactions ------------------------------------------------------------------------------------
    def log_interaction(self, question: str, answer: str = "", sql: str | None = None, tables: list[str] | None = None,
                        mode: str = "", model: str = "", seconds: float = 0.0, ok: bool = True,
                        source: str = "cli") -> int:
        cur = self._exec(
            "INSERT INTO interactions(ts, source, question, answer, sql, tables, mode, model, seconds, ok) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (_now(), source, question.strip(), answer, sql, json.dumps(tables or []), mode, model,
             round(seconds, 2), int(ok)))
        return int(cur.lastrowid)

    def interaction(self, iid: int) -> dict | None:
        rows = self._rows("SELECT i.*, f.rating, f.reason, f.comment, f.corrected_sql FROM interactions i "
                          "LEFT JOIN feedback f ON f.interaction_id = i.id WHERE i.id = ?", (iid,))
        return self._decode(rows[0]) if rows else None

    def last_interaction(self) -> dict | None:
        rows = self._rows("SELECT id FROM interactions ORDER BY id DESC LIMIT 1")
        return self.interaction(rows[0]["id"]) if rows else None

    def history(self, limit: int = 50) -> list[dict]:
        rows = self._rows("SELECT i.*, f.rating, f.reason, f.comment, f.corrected_sql FROM interactions i "
                          "LEFT JOIN feedback f ON f.interaction_id = i.id ORDER BY i.id DESC LIMIT ?", (limit,))
        return [self._decode(r) for r in rows]

    @staticmethod
    def _decode(row: dict) -> dict:
        row["tables"] = json.loads(row.get("tables") or "[]")
        return row

    # -- explicit feedback -------------------------------------------------------------------------------
    def add_feedback(self, interaction_id: int, rating: int, reason: str = "", comment: str = "",
                     corrected_sql: str | None = None, corrected_tables: list[str] | None = None) -> dict:
        """Record 👍 (+1) or 👎 (-1). Updates the example bank and the training pairs to match.

        - 👍 on an answer with SQL: the pair becomes a verified example.
        - 👎: the SQL becomes an "avoid" hint. With a correction, the corrected SQL becomes a verified example
          and (corrected, rejected) becomes a preference pair for fine-tuning.
        The caller must have run `corrected_sql` through `Session.query` first.
        """
        it = self.interaction(interaction_id)
        if it is None:
            raise ValueError(f"no interaction {interaction_id}")
        rating = 1 if rating > 0 else -1
        self._exec("INSERT INTO feedback(interaction_id, ts, rating, reason, comment, corrected_sql) "
                   "VALUES (?,?,?,?,?,?) ON CONFLICT(interaction_id) DO UPDATE SET ts=excluded.ts, "
                   "rating=excluded.rating, reason=COALESCE(NULLIF(excluded.reason, ''), feedback.reason), "
                   "comment=COALESCE(NULLIF(excluded.comment, ''), feedback.comment), "
                   "corrected_sql=COALESCE(excluded.corrected_sql, feedback.corrected_sql)",
                   (interaction_id, _now(), rating, reason, comment, corrected_sql))
        self._exec("DELETE FROM examples WHERE interaction_id = ?", (interaction_id,))  # a changed mind replaces
        q, sql, tables = it["question"], it.get("sql"), it["tables"]
        if rating > 0 and sql:
            self.add_example(q, sql, tables, "verified", "thumbs_up", interaction_id)
        if rating < 0:
            if sql:
                self.add_example(q, sql, tables, "avoid", "thumbs_down", interaction_id)
            if corrected_sql:
                self.add_example(q, corrected_sql, corrected_tables or tables, "verified", "correction",
                                 interaction_id)
                self.add_pair(q, corrected_sql, sql, "correction")
        return self.interaction(interaction_id) or {}

    # -- example bank ------------------------------------------------------------------------------------
    def add_example(self, question: str, sql: str, tables: list[str] | None = None, status: str = "verified",
                    source: str = "manual", interaction_id: int | None = None) -> None:
        self._exec("INSERT OR IGNORE INTO examples(ts, question, sql, tables, status, source, interaction_id) "
                   "VALUES (?,?,?,?,?,?,?)",
                   (_now(), question.strip(), sql.strip().rstrip(";"), json.dumps(tables or []), status, source,
                    interaction_id))

    def examples(self, status: str | None = "verified") -> list[dict]:
        where, params = ("WHERE status = ?", (status,)) if status else ("", ())
        return [self._decode(r) for r in self._rows(f"SELECT * FROM examples {where} ORDER BY id DESC", params)]

    def delete_example(self, example_id: int) -> bool:
        return self._exec("DELETE FROM examples WHERE id = ?", (example_id,)).rowcount > 0

    def mark_used(self, ids: list[int]) -> None:
        for i in ids:
            self._exec("UPDATE examples SET uses = uses + 1 WHERE id = ?", (i,))

    # -- training pairs ----------------------------------------------------------------------------------
    def add_pair(self, question: str, chosen: str, rejected: str | None, source: str) -> None:
        self._exec("INSERT OR IGNORE INTO pairs(ts, question, chosen, rejected, source) VALUES (?,?,?,?,?)",
                   (_now(), question.strip(), chosen.strip().rstrip(";"), (rejected or "").strip().rstrip(";") or None,
                    source))

    def pairs(self) -> list[dict]:
        return self._rows("SELECT * FROM pairs ORDER BY id")

    # -- behaviour ---------------------------------------------------------------------------------------
    def log_event(self, kind: str, interaction_id: int | None = None, /, **payload) -> None:
        self._exec("INSERT INTO events(ts, kind, interaction_id, payload) VALUES (?,?,?,?)",
                   (_now(), kind, interaction_id, json.dumps(payload) if payload else None))

    def events(self, kind: str | None = None, limit: int = 500) -> list[dict]:
        where, params = ("WHERE kind = ?", (kind,)) if kind else ("", ())
        rows = self._rows(f"SELECT * FROM events {where} ORDER BY id DESC LIMIT ?", (*params, limit))
        for r in rows:
            r["payload"] = json.loads(r["payload"]) if r.get("payload") else {}
        return rows

    def table_usage(self) -> dict[str, float]:
        """How useful each table has been: answered questions, weighted up by 👍 and good signals, down by 👎."""
        score: dict[str, float] = {}
        rows = self._rows("SELECT i.id, i.tables, f.rating FROM interactions i LEFT JOIN feedback f "
                          "ON f.interaction_id = i.id WHERE i.ok = 1 AND i.tables IS NOT NULL")
        ev: dict[int, float] = {}
        for e in self._rows("SELECT interaction_id, kind FROM events WHERE interaction_id IS NOT NULL"):
            ev[e["interaction_id"]] = ev.get(e["interaction_id"], 0.0) + EVENT_WEIGHT.get(e["kind"], 0.0)
        for r in rows:
            w = 1.0 + 2.0 * (r["rating"] or 0) + ev.get(r["id"], 0.0)
            for t in json.loads(r["tables"] or "[]"):
                score[t] = score.get(t, 0.0) + w
        return {t: s for t, s in score.items() if s > 0}

    def frequent_questions(self, limit: int = 8) -> list[dict]:
        """Questions asked more than once or approved, excluding ones the user marked as wrong."""
        rows = self._rows(
            "SELECT lower(trim(i.question)) AS k, min(i.question) AS question, count(*) AS n, "
            "max(coalesce(f.rating, 0)) AS best, min(coalesce(f.rating, 0)) AS worst, max(i.ts) AS last "
            "FROM interactions i LEFT JOIN feedback f ON f.interaction_id = i.id WHERE i.ok = 1 "
            "GROUP BY 1 HAVING worst >= 0 AND (n >= 2 OR best > 0) ORDER BY (n + 2 * best) DESC, last DESC LIMIT ?",
            (limit,))
        return [{"question": r["question"], "count": r["n"], "approved": r["best"] > 0} for r in rows]

    # -- preferences -------------------------------------------------------------------------------------
    def set_pref(self, key: str, value) -> None:
        self._exec("INSERT INTO prefs(key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                   (key, json.dumps(value)))

    def get_pref(self, key: str, default=None):
        rows = self._rows("SELECT value FROM prefs WHERE key = ?", (key,))
        return json.loads(rows[0]["value"]) if rows else default

    def reset_personalisation(self) -> None:
        """Forget behaviour signals and preferences. Ratings, corrections and the example bank are kept."""
        self._exec("DELETE FROM events")
        self._exec("DELETE FROM prefs")

    # -- stats -------------------------------------------------------------------------------------------
    def stats(self, days: int = 14) -> dict:
        one = lambda sql, p=(): (self._rows(sql, p) or [{"n": 0}])[0]["n"]  # noqa: E731
        up = one("SELECT count(*) AS n FROM feedback WHERE rating > 0")
        down = one("SELECT count(*) AS n FROM feedback WHERE rating < 0")
        since = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
        daily = self._rows(
            "SELECT substr(i.ts, 1, 10) AS day, count(*) AS questions, "
            "sum(CASE WHEN f.rating > 0 THEN 1 ELSE 0 END) AS up, sum(CASE WHEN f.rating < 0 THEN 1 ELSE 0 END) AS down "
            "FROM interactions i LEFT JOIN feedback f ON f.interaction_id = i.id WHERE i.ts >= ? GROUP BY 1 ORDER BY 1",
            (since,))
        reasons = self._rows("SELECT coalesce(nullif(reason, ''), 'not given') AS reason, count(*) AS n FROM feedback "
                             "WHERE rating < 0 GROUP BY 1 ORDER BY 2 DESC")
        return {
            "questions": one("SELECT count(*) AS n FROM interactions"),
            "rated": up + down, "up": up, "down": down,
            "approval": round(up / (up + down), 3) if up + down else None,
            "corrections": one("SELECT count(*) AS n FROM feedback WHERE corrected_sql IS NOT NULL"),
            "examples": one("SELECT count(*) AS n FROM examples WHERE status = 'verified'"),
            "avoid": one("SELECT count(*) AS n FROM examples WHERE status = 'avoid'"),
            "pairs": one("SELECT count(*) AS n FROM pairs"),
            "preference_pairs": one("SELECT count(*) AS n FROM pairs WHERE rejected IS NOT NULL"),
            "examples_used": one("SELECT coalesce(sum(uses), 0) AS n FROM examples"),
            "daily": daily, "reasons": reasons,
        }
