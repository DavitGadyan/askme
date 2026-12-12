"""A scripted fake chat model that supports tool calling (bind_tools) for offline tests."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedChatModel(BaseChatModel):
    """Responds with a sequence of AIMessages, or a function of the incoming messages."""

    script: list[Any] = []
    responder: Callable[[list[BaseMessage]], AIMessage] | None = None
    calls: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        if self.responder is not None:
            msg = self.responder(messages)
        elif self.script:
            item = self.script.pop(0)
            msg = item if isinstance(item, AIMessage) else AIMessage(content=str(item))
        else:
            msg = AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def tool_call(name: str, args: dict, i: int = 0) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}_{i}",
                                              "type": "tool_call"}])
