"""Build the yoda deep agent (LangChain Deep Agents) for a session + chat model."""

from __future__ import annotations

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from langchain.agents.middleware import TodoListMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver

from yoda.agent.prompts import SYSTEM_PROMPT, context_block
from yoda.agent.session import Session
from yoda.agent.subagents import build_subagents
from yoda.agent.tools import build_tools


def build_agent(session: Session, model: BaseChatModel, *, planning: bool = True, subagents: bool = True,
                checkpointer=None):
    session.ws.ensure()
    tools = build_tools(session)
    backend = CompositeBackend(
        default=StateBackend(),
        routes={
            "/reports/": FilesystemBackend(root_dir=session.ws.reports_dir, virtual_mode=True),
            "/memories/": FilesystemBackend(root_dir=session.ws.memories_dir, virtual_mode=True),
        },
    )
    return create_deep_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT + context_block(session),
        subagents=build_subagents(tools) if subagents else [],
        middleware=[TodoListMiddleware()] if planning else (),
        backend=backend,
        memory=["/memories/AGENTS.md"],
        checkpointer=checkpointer if checkpointer is not None else MemorySaver(),
        name="yoda",
    )
