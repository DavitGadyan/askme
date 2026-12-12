"""GuardedChatModel: wraps any LangChain chat model so every call passes through the gateway.

On the way in, tool results are treated as data (instruction-like text is neutralised). On the way out, final
answers are checked for leaked secrets, sensitive personal data and figures no query result supports.
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from yoda.gateway.checks import BLOCK


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return content or ""


class GuardedChatModel(BaseChatModel):
    inner: Any = None       # the real chat model (or the runnable returned by its bind_tools)
    gateway: Any = None     # yoda.gateway.core.Gateway
    label: str = ""

    @property
    def _llm_type(self) -> str:
        return "yoda-guarded"

    def bind_tools(self, tools, **kwargs):
        return self.model_copy(update={"inner": self.inner.bind_tools(tools, **kwargs)})

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        gw = self.gateway
        clean: list[BaseMessage] = []
        evidence: list[str] = []
        for m in messages:
            if isinstance(m, ToolMessage):
                text = _text(m.content)
                safe = gw.sanitize_data(text)
                if safe != text:
                    m = m.model_copy(update={"content": safe})
                evidence.append(safe)
            elif isinstance(m, HumanMessage):
                evidence.append(_text(m.content))
            clean.append(m)
        t0 = time.time()
        msg = self.inner.invoke(clean, stop=stop, **kwargs)
        ms = int((time.time() - t0) * 1000)
        if not isinstance(msg, AIMessage):
            msg = AIMessage(content=_text(getattr(msg, "content", msg)))
        usage = getattr(msg, "usage_metadata", None) or {}
        gw.trace("model", None, ms=ms, model=self.label, tokens=usage.get("total_tokens"),
                 tool_calls=len(msg.tool_calls or []) or None)
        text = _text(msg.content)
        if text and not msg.tool_calls:
            v = gw.check_output(text, evidence)
            if v.blocked:
                msg = AIMessage(content=v.message, id=msg.id)
            elif v.text != text:
                msg = msg.model_copy(update={"content": v.text})
        return ChatResult(generations=[ChatGeneration(message=msg)])


def guard(model, gateway, label: str = ""):
    """Wrap `model` unless the gateway is off or the model is already wrapped."""
    if gateway is None or not gateway.enabled or isinstance(model, GuardedChatModel):
        return model
    return GuardedChatModel(inner=model, gateway=gateway, label=label)


__all__ = ["GuardedChatModel", "guard", "BLOCK"]
