"""Ollama runtime (CPU, macOS, Windows, and GPU fallback)."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time

import httpx
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

from yoda.models.catalog import ModelSpec
from yoda.models.runtime.base import Runtime, RuntimeError_

INSTALL_SH = "curl -fsSL https://ollama.com/install.sh | sh"


class OllamaRuntime(Runtime):
    name = "ollama"
    default_url = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

    def __init__(self, base_url: str | None = None):
        super().__init__(base_url)
        if not self.base_url.startswith("http"):
            self.base_url = "http://" + self.base_url

    def is_installed(self) -> bool:
        return shutil.which("ollama") is not None or self.healthy()

    def install_command(self) -> str | None:
        if platform.system() == "Linux":
            return INSTALL_SH
        return None

    def install(self, console: Console) -> None:
        cmd = self.install_command()
        if cmd is None:
            console.print(
                "[yellow]Install Ollama from https://ollama.com/download, start it, then re-run `yoda setup`.[/]"
            )
            raise RuntimeError_("manual install required")
        console.print(f"[dim]$ {cmd}[/]")
        rc = subprocess.call(cmd, shell=True)
        if rc != 0:
            raise RuntimeError_(f"Ollama installer exited with {rc}")

    def healthy(self) -> bool:
        try:
            return httpx.get(f"{self.base_url}/api/version", timeout=2).status_code == 200
        except httpx.HTTPError:
            return False

    def ensure_daemon(self, console: Console | None = None) -> None:
        if self.healthy():
            return
        exe = shutil.which("ollama")
        if not exe:
            raise RuntimeError_("Ollama is not installed. Run `yoda setup`.")
        if console:
            console.print("[dim]starting ollama serve…[/]")
        subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        for _ in range(40):
            if self.healthy():
                return
            time.sleep(0.5)
        raise RuntimeError_("Ollama daemon did not start")

    def list_models(self) -> list[str]:
        try:
            r = httpx.get(f"{self.base_url}/api/tags", timeout=5)
            return [m["name"] for m in r.json().get("models", [])]
        except (httpx.HTTPError, ValueError):
            return []

    def has_model(self, model: ModelSpec) -> bool:
        names = self.list_models()
        tag = model.ollama
        return tag in names or (":" not in tag and f"{tag}:latest" in names)

    def pull(self, model: ModelSpec, console: Console) -> None:
        self.ensure_daemon(console)
        with Progress(
            TextColumn("[green]pull[/] {task.description}"), BarColumn(), DownloadColumn(), TransferSpeedColumn(),
            console=console, transient=True,
        ) as prog:
            task = prog.add_task(model.ollama, total=None)
            with httpx.stream("POST", f"{self.base_url}/api/pull", json={"model": model.ollama}, timeout=None) as r:
                for line in r.iter_lines():
                    if not line:
                        continue
                    ev = json.loads(line)
                    if "error" in ev:
                        raise RuntimeError_(ev["error"])
                    if ev.get("total"):
                        prog.update(task, total=ev["total"], completed=ev.get("completed", 0))
                    prog.update(task, description=f"{model.ollama} · {ev.get('status', '')}")
        console.print(f"[green]✓[/] pulled {model.ollama}")

    def start(self, model: ModelSpec, console: Console | None = None, wait: bool = True) -> None:
        self.ensure_daemon(console)

    def served_name(self, model: ModelSpec) -> str:
        return model.ollama

    def chat_model(self, model: ModelSpec, *, temperature: float = 0.0, num_ctx: int = 8192):
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model.ollama, base_url=self.base_url, temperature=temperature, num_ctx=num_ctx)
