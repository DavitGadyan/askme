"""`yoda gateway serve`: an OpenAI-compatible proxy on 127.0.0.1 that applies the gateway checks.

Other local tools (scripts, notebooks, BI plug-ins) can point at it instead of at vLLM/Ollama directly and get
the same protection: input checks, data sanitising for tool messages, and output checks on non-streamed replies.
Streamed replies get input checks only, because the text leaves before it can be inspected.
"""

from __future__ import annotations

import json
import time
import uuid

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from yoda.gateway.core import Gateway


def _content_text(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content or ""


def _set_content(msg: dict, text: str) -> None:
    if isinstance(msg.get("content"), list):
        msg["content"] = [{"type": "text", "text": text}]
    else:
        msg["content"] = text


def _refusal(model: str, text: str, rule: str, stream: bool):
    cid = f"chatcmpl-yoda-{uuid.uuid4().hex[:12]}"
    headers = {"x-yoda-guardrail": f"blocked:{rule}"}
    if stream:
        def gen():
            chunk = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": text},
                                  "finish_reason": "content_filter"}]}
            yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)
    body = {"id": cid, "object": "chat.completion", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "content_filter"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
    return JSONResponse(body, headers=headers)


def create_app(upstream: str, gateway: Gateway, *, api_key: str | None = None,
               transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    """`upstream` is the OpenAI-compatible base URL of the real model server, e.g. http://127.0.0.1:8000/v1."""
    upstream = upstream.rstrip("/")
    app = FastAPI(title="yoda gateway", docs_url=None, redoc_url=None, openapi_url=None)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def client() -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=httpx.Timeout(600, connect=5), transport=transport, headers=headers)

    @app.get("/health")
    async def health():
        return {"status": "ok", "upstream": upstream, "guardrails": gateway.enabled}

    @app.get("/v1/models")
    async def models():
        async with client() as c:
            r = await c.get(f"{upstream}/models")
        return JSONResponse(r.json(), status_code=r.status_code)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return JSONResponse({"error": {"message": "invalid JSON", "type": "invalid_request_error"}}, 400)
        messages = body.get("messages") or []
        model = body.get("model", "")
        stream = bool(body.get("stream"))
        evidence: list[str] = []
        last_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
        if last_user is not None:
            v = gateway.check_input(_content_text(last_user.get("content")), stage="proxy_input")
            if v.blocked:
                return _refusal(model, v.message, v.rules[-1], stream)
            _set_content(last_user, v.text)
        for m in messages:
            if m.get("role") == "tool":
                _set_content(m, gateway.sanitize_data(_content_text(m.get("content")), stage="proxy_tool"))
                evidence.append(_content_text(m.get("content")))
            elif m.get("role") == "user":
                evidence.append(_content_text(m.get("content")))
        t0 = time.time()
        if stream:
            async def relay():
                async with client() as c:
                    async with c.stream("POST", f"{upstream}/chat/completions", json=body) as r:
                        async for chunk in r.aiter_bytes():
                            yield chunk
                gateway.trace("model", None, ms=int((time.time() - t0) * 1000), model=model, via="proxy-stream")
            return StreamingResponse(relay(), media_type="text/event-stream")
        async with client() as c:
            r = await c.post(f"{upstream}/chat/completions", json=body)
        try:
            data = r.json()
        except json.JSONDecodeError:
            return JSONResponse({"error": {"message": "upstream returned non-JSON", "type": "upstream_error"}}, 502)
        gateway.trace("model", None, ms=int((time.time() - t0) * 1000), model=model, via="proxy",
                      tokens=(data.get("usage") or {}).get("total_tokens"))
        flagged = ""
        for choice in data.get("choices") or []:
            msg = choice.get("message") or {}
            text = msg.get("content")
            if isinstance(text, str) and text and not msg.get("tool_calls"):
                out = gateway.check_output(text, evidence, stage="proxy_output")
                if out.blocked:
                    msg["content"], choice["finish_reason"] = out.message, "content_filter"
                else:
                    msg["content"] = out.text
                if out.rules:
                    flagged = ",".join(out.rules)
        return JSONResponse(data, status_code=r.status_code,
                            headers={"x-yoda-guardrail": flagged} if flagged else None)

    return app
