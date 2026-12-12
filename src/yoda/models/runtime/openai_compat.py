"""Any OpenAI-compatible local server (LM Studio, llama.cpp server, office GPU box)."""

from __future__ import annotations

import httpx
from rich.console import Console

from yoda.models.catalog import ModelSpec
from yoda.models.runtime.base import Runtime, RuntimeError_


class OpenAICompatRuntime(Runtime):
    name = "openai"
    default_url = "http://127.0.0.1:1234/v1"

    def __init__(self, base_url: str | None = None, served: str | None = None):
        super().__init__(base_url)
        self.served = served

    def is_installed(self) -> bool:
        return True

    def install_command(self):
        return None

    def install(self, console: Console) -> None:
        raise RuntimeError_("openai-compatible endpoints are managed externally")

    def healthy(self) -> bool:
        try:
            return httpx.get(f"{self.base_url}/models", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False

    def has_model(self, model: ModelSpec) -> bool:
        return True

    def pull(self, model: ModelSpec, console: Console) -> None:
        console.print("[yellow]Load the model in your OpenAI-compatible server manually.[/]")

    def served_name(self, model: ModelSpec) -> str:
        return self.served or model.id

    def chat_model(self, model: ModelSpec, *, temperature: float = 0.0, num_ctx: int = 8192):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(base_url=self.base_url, api_key="local", model=self.served_name(model),
                          temperature=temperature, max_tokens=2048, timeout=600)
