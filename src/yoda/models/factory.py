"""Resolve the configured model + runtime into a LangChain chat model."""

from __future__ import annotations

from dataclasses import dataclass

from rich.console import Console

from yoda.config import Settings
from yoda.hardware import detect
from yoda.models.catalog import ModelSpec, get_model
from yoda.models.runtime.base import Runtime
from yoda.models.runtime.ollama import OllamaRuntime
from yoda.models.runtime.openai_compat import OpenAICompatRuntime
from yoda.models.runtime.vllm import VLLMRuntime
from yoda.models.selector import select


def make_runtime(name: str, base_url: str | None = None, served: str | None = None) -> Runtime:
    if name == "vllm":
        return VLLMRuntime(base_url, served=served)
    if name == "ollama":
        return OllamaRuntime(base_url)
    if name == "openai":
        return OpenAICompatRuntime(base_url, served)
    raise ValueError(f"unknown runtime {name!r} (vllm|ollama|openai)")


@dataclass
class ActiveModel:
    spec: ModelSpec
    runtime: Runtime
    agent_mode: str

    @property
    def label(self) -> str:
        return f"{self.runtime.served_name(self.spec)} ({self.runtime.name})"


def resolve(settings: Settings, model_override: str | None = None) -> ActiveModel:
    mc = settings.model
    if model_override or mc.id:
        spec = get_model(model_override or mc.id)  # type: ignore[arg-type]
        runtime_name = mc.runtime
        if runtime_name is None:
            runtime_name = select(detect()).runtime
    else:
        plan = select(detect())
        spec, runtime_name = plan.model, plan.runtime
    runtime = make_runtime(runtime_name, mc.base_url, mc.name)
    if settings.learn.adapter and runtime_name == "vllm":
        from yoda.learn.train import ADAPTER_NAME, find_adapter

        adapter = find_adapter(settings.learn.adapter)
        if adapter and adapter.get("model") == spec.id:
            runtime.lora = (ADAPTER_NAME, adapter["path"])
    mode = mc.agent_mode or spec.agent_mode
    return ActiveModel(spec, runtime, mode)


def chat_model(active: ActiveModel, settings: Settings, console: Console | None = None, start: bool = True,
               gateway=None):
    """The chat model for `active`. With a gateway, every call passes through its guardrails."""
    if start:
        active.runtime.start(active.spec, console)
    model = active.runtime.chat_model(active.spec, temperature=settings.model.temperature,
                                      num_ctx=settings.model.num_ctx)
    if gateway is not None:
        from yoda.gateway.model import guard

        model = guard(model, gateway, active.label)
    return model
