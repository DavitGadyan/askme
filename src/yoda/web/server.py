"""`yoda web`: a small local web UI (FastAPI + one static page, no build step, no CDN).

Bound to 127.0.0.1. Every API call needs the per-launch token that is embedded in the page, and requests from
another origin are refused, so other sites open in the browser cannot drive it.
"""

from __future__ import annotations

import json
import queue
import secrets
import threading
from importlib import resources

import duckdb
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from yoda import __version__
from yoda.agent.guard import GuardError
from yoda.cli.banner import PALETTE, SPRITE

MAX_ROWS = 200


def logo_svg(size: int = 32) -> str:
    cells = []
    for y, row in enumerate(SPRITE):
        for x, ch in enumerate(row):
            if ch in PALETTE:
                cells.append(f'<rect x="{x}" y="{y}" width="1.02" height="1.02" fill="{PALETTE[ch]}"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" width="{size}" height="{size}" '
            f'shape-rendering="crispEdges" role="img" aria-label="yoda owl">{"".join(cells)}</svg>')


def frame(df: pd.DataFrame | None, limit: int = MAX_ROWS) -> dict:
    if df is None:
        return {"columns": [], "rows": [], "total": 0, "numeric": []}
    head = df.head(limit)
    rows = json.loads(head.to_json(orient="values", date_format="iso", default_handler=str))
    numeric = [str(c) for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    return {"columns": [str(c) for c in df.columns], "rows": rows, "total": len(df), "numeric": numeric}


def create_app(session, runner, model_label: str = "", token: str | None = None) -> FastAPI:
    token = token or secrets.token_urlsafe(24)
    app = FastAPI(title="yoda", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.token = token
    lock = threading.Lock()
    runner.source = "web"
    page = resources.files("yoda.web").joinpath("static/index.html").read_text(encoding="utf-8")

    def store():
        return session.feedback

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            origin = request.headers.get("origin")
            host = request.headers.get("host", "")
            if origin and origin.split("://", 1)[-1] != host:
                return JSONResponse({"error": "cross-origin request refused"}, 403)
            if not secrets.compare_digest(request.headers.get("x-yoda-token", ""), token):
                return JSONResponse({"error": "missing or wrong token: open the link printed by `yoda web`"}, 401)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    async def index(t: str = ""):
        if not secrets.compare_digest(t, token):
            return HTMLResponse("<h3>yoda</h3><p>Open the full link printed by <code>yoda web</code> "
                                "(it carries a one-time token).</p>", 401)
        html = (page.replace("__TOKEN__", token).replace("__LOGO__", logo_svg(30))
                .replace("__VERSION__", __version__))
        return HTMLResponse(html, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

    @app.get("/favicon.ico")
    async def favicon():
        from fastapi.responses import Response

        return Response(logo_svg(32), media_type="image/svg+xml")

    # ---- state ------------------------------------------------------------------------------------------
    @app.get("/api/state")
    def state():
        from yoda.learn.behavior import preferences, suggestions

        st = store()
        usage = st.table_usage() if st else {}
        tables = [{"name": t["table_fqn"], "rows": t.get("row_count") or 0,
                   "description": (t.get("description") or "")[:200], "usage": round(usage.get(t["table_fqn"], 0), 1)}
                  for t in session.catalog.tables()]
        tables.sort(key=lambda t: (-t["usage"], t["name"]))
        return {"model": model_label, "mode": runner.mode, "tables": tables,
                "suggestions": suggestions(session, st), "prefs": preferences(st),
                "history": [{"id": h["id"], "question": h["question"], "rating": h.get("rating")}
                            for h in (st.history(25) if st else [])],
                "learning": st is not None}

    # ---- ask --------------------------------------------------------------------------------------------
    @app.post("/api/ask")
    async def ask(request: Request):
        body = await request.json()
        question = (body.get("question") or "").strip()
        if not question:
            raise HTTPException(400, "empty question")
        mode = body.get("mode") if body.get("mode") in ("deep", "fast") else None
        q: queue.Queue = queue.Queue()

        def work():
            with lock:
                start = len(session.queries)
                try:
                    res = runner.ask(question, lambda kind, data: q.put({"type": kind, **_slim(data)}), mode=mode)
                    ran = session.queries[start:]
                    from yoda.learn.behavior import follow_ups

                    done = {"type": "done", "interaction_id": res.interaction_id, "text": res.text,
                            "sql": res.final_sql, "tables": res.tables, "seconds": res.seconds, "mode": res.mode,
                            "examples_used": res.examples_used, "result": frame(ran[-1].df if ran else None),
                            "follow_ups": follow_ups(session, res.tables, res.final_sql)}
                    if store() is not None and res.interaction_id:
                        store().log_event("answer_shown", res.interaction_id)
                    q.put(done)
                except Exception as e:  # noqa: BLE001 - report, keep the server alive
                    q.put({"type": "error", "text": f"{type(e).__name__}: {str(e)[:300]}"})
                finally:
                    q.put(None)

        threading.Thread(target=work, daemon=True).start()

        def stream():
            while True:
                item = q.get()
                if item is None:
                    break
                yield json.dumps(item, default=str) + "\n"

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    def _slim(data: dict) -> dict:
        out = {}
        for k, v in data.items():
            if k == "args":
                out["args"] = {a: (str(b)[:1500]) for a, b in (v or {}).items()}
            elif k == "content":
                out["content"] = str(v)[:1500]
            elif k == "todos":
                out["todos"] = [{"content": t.get("content"), "status": t.get("status")} for t in v]
            else:
                out[k] = v
        return out

    @app.post("/api/sql")
    async def sql(request: Request):
        body = await request.json()
        try:
            res = session.query(body.get("sql") or "")
        except GuardError as e:
            return JSONResponse({"error": f"blocked: {e}"}, 400)
        except duckdb.Error as e:
            return JSONResponse({"error": str(e).splitlines()[0]}, 400)
        return {"sql": res.sql, "result": frame(res.df)}

    # ---- feedback ---------------------------------------------------------------------------------------
    def _need_store():
        st = store()
        if st is None:
            raise HTTPException(409, "learning is switched off")
        return st

    @app.post("/api/feedback")
    async def feedback(request: Request):
        body = await request.json()
        st = _need_store()
        try:
            it = st.add_feedback(int(body["interaction_id"]), int(body["rating"]), reason=body.get("reason") or "",
                                 comment=body.get("comment") or "")
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e)) from e
        session.refresh_usage()
        return {"ok": True, "rating": it.get("rating"), "example": bool(it.get("sql")) and it.get("rating") == 1}

    @app.post("/api/fix")
    async def fix(request: Request):
        """Save a corrected query. It must pass the read-only guard and run before it is stored."""
        body = await request.json()
        st = _need_store()
        try:
            res = session.query(body.get("sql") or "")
        except GuardError as e:
            return JSONResponse({"error": f"blocked: {e}"}, 400)
        except duckdb.Error as e:
            return JSONResponse({"error": str(e).splitlines()[0]}, 400)
        try:
            st.add_feedback(int(body["interaction_id"]), -1, reason=body.get("reason") or "corrected",
                            corrected_sql=res.sql, corrected_tables=session.tables_in(res.sql))
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e)) from e
        session.refresh_usage()
        return {"ok": True, "sql": res.sql, "result": frame(res.df)}

    @app.post("/api/event")
    async def event(request: Request):
        body = await request.json()
        st = store()
        kind = str(body.get("kind") or "")[:40]
        from yoda.learn.store import EVENT_WEIGHT

        if st is not None and (kind in EVENT_WEIGHT or kind == "answer_shown"):
            payload = {k: str(v)[:200] for k, v in (body.get("payload") or {}).items()}
            st.log_event(kind, body.get("interaction_id"), **payload)
            session.refresh_usage()
        return {"ok": True}

    @app.post("/api/prefs")
    async def prefs(request: Request):
        body = await request.json()
        st = _need_store()
        if body.get("key") not in ("auto_chart", "chart_kind", "show_sql"):
            raise HTTPException(400, "unknown preference")
        st.set_pref(body["key"], body.get("value"))
        return {"ok": True}

    @app.post("/api/reset")
    def reset():
        _need_store().reset_personalisation()
        session.refresh_usage()
        return {"ok": True}

    @app.delete("/api/examples/{example_id}")
    def delete_example(example_id: int):
        return {"ok": _need_store().delete_example(example_id)}

    @app.post("/api/export-dataset")
    def export_dataset():
        from yoda.learn.dataset import export

        _need_store()
        return export(session)

    # ---- insights ---------------------------------------------------------------------------------------
    @app.get("/api/insights")
    def insights():
        from yoda.evals.runner import list_runs, load_run
        from yoda.gateway.core import Gateway
        from yoda.learn.behavior import preferences
        from yoda.learn.train import status as train_status

        st = store()
        gw = Gateway.for_session(session)
        runs = []
        for p in list_runs(session.ws.evals_dir)[-12:]:
            try:
                r = load_run(p)
            except (OSError, json.JSONDecodeError):
                continue
            runs.append({"file": p.name, "suite": r["suite"], "mode": r["mode"], "model": r["model"],
                         "label": r.get("label", ""), "started": r["started"], **r["summary"]})
        return {
            "feedback": st.stats() if st else None,
            "examples": [{"id": e["id"], "question": e["question"], "sql": e["sql"], "source": e.get("source"),
                          "uses": e.get("uses") or 0, "status": e["status"]}
                         for e in (st.examples(None)[:100] if st else [])],
            "evals": runs,
            "gateway": {"enabled": gw.enabled, **gw.stats(),
                        "recent": [r for r in gw.tail(400) if r.get("stage") != "model"][-25:][::-1]},
            "prefs": preferences(st),
            "training": train_status(session),
        }

    return app
