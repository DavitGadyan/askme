"""Runtime protocol: something that serves a local model over HTTP."""

from __future__ import annotations

from abc import ABC, abstractmethod

from langchain_core.language_models.chat_models import BaseChatModel
from rich.console import Console

from yoda.models.catalog import ModelSpec


class RuntimeError_(Exception):
    pass


class Runtime(ABC):
    name: str = "base"

    def __init__(self, base_url: str | None = None):
        self.base_url = base_url or self.default_url

    default_url: str = ""

    @abstractmethod
    def is_installed(self) -> bool: ...

    @abstractmethod
    def install_command(self) -> list[str] | str | None:
        """The command that would install this runtime (shown to the user before running)."""

    @abstractmethod
    def install(self, console: Console) -> None: ...

    @abstractmethod
    def healthy(self) -> bool: ...

    @abstractmethod
    def has_model(self, model: ModelSpec) -> bool: ...

    @abstractmethod
    def pull(self, model: ModelSpec, console: Console) -> None: ...

    def start(self, model: ModelSpec, console: Console | None = None, wait: bool = True) -> None:
        """Make sure the server is running with this model. Default: nothing to do."""

    def stop(self) -> None:
        pass

    @abstractmethod
    def chat_model(self, model: ModelSpec, *, temperature: float = 0.0, num_ctx: int = 8192) -> BaseChatModel: ...

    def openai_base_url(self) -> str:
        """The runtime's OpenAI-compatible endpoint (used by the gateway proxy)."""
        url = self.base_url.rstrip("/")
        return url if url.endswith("/v1") else url + "/v1"

    def served_name(self, model: ModelSpec) -> str:
        return model.id
