"""vLLM runtime (NVIDIA GPU on Linux), installed into an isolated uv venv under ~/.yoda/runtimes/vllm."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import httpx
from rich.console import Console

from yoda.config import yoda_home
from yoda.models.catalog import ModelSpec
from yoda.models.runtime.base import Runtime, RuntimeError_


class VLLMRuntime(Runtime):
    name = "vllm"
    default_url = "http://127.0.0.1:8011/v1"

    PROBE_PORTS = (*range(8000, 8021), 8080)

    def __init__(self, base_url: str | None = None, max_model_len: int = 16384, gpu_util: float = 0.85,
                 served: str | None = None):
        super().__init__(base_url)
        self.served = served
        self.lora: tuple[str, str] | None = None  # (name, path) of a fine-tuned adapter to serve
        self.venv = yoda_home() / "runtimes" / "vllm"
        self.pidfile = yoda_home() / "runtimes" / "vllm.pid"
        self.logfile = yoda_home() / "logs" / "vllm.log"
        self.max_model_len = max_model_len
        self.gpu_util = gpu_util

    @property
    def exe(self) -> Path:
        own = self.venv / ("Scripts" if os.name == "nt" else "bin") / "vllm"
        if own.exists():
            return own
        system = shutil.which("vllm")
        if system:
            return Path(system)
        for cand in (Path.home() / "vllm-env", Path.home() / ".venvs" / "vllm", Path.home() / ".vllm"):
            exe = cand / "bin" / "vllm"
            if exe.exists():
                return exe
        return own

    def is_installed(self) -> bool:
        return self.exe.exists()

    def find_existing(self, model: ModelSpec) -> tuple[str, str] | None:
        """Find an already-running vLLM/OpenAI-compatible server on localhost that serves this model."""
        urls = [self.base_url] + [f"http://127.0.0.1:{p}/v1" for p in self.PROBE_PORTS]
        for url in dict.fromkeys(urls):
            try:
                data = httpx.get(f"{url}/models", timeout=0.4).json().get("data", [])
            except (httpx.HTTPError, ValueError, AttributeError):
                continue
            for m in data:
                if m.get("root") == model.hf or m.get("id") in (model.id, model.hf):
                    return url, m["id"]
        return None

    def adopt_existing(self, model: ModelSpec) -> bool:
        found = self.find_existing(model)
        if found:
            self.base_url, self.served = found
            return True
        return False

    def install_command(self) -> list[str]:
        return ["uv", "venv", str(self.venv), "--python", "3.12", "&&", "uv", "pip", "install",
                "--python", str(self.venv), "vllm"]

    def install(self, console: Console) -> None:
        uv = shutil.which("uv")
        if not uv:
            raise RuntimeError_("uv is required to install vLLM (https://docs.astral.sh/uv/)")
        self.venv.parent.mkdir(parents=True, exist_ok=True)
        console.print(f"[dim]$ uv venv {self.venv} --python 3.12[/]")
        if subprocess.call([uv, "venv", str(self.venv), "--python", "3.12", "--allow-existing"]) != 0:
            raise RuntimeError_("failed to create vLLM venv")
        console.print(f"[dim]$ uv pip install --python {self.venv} vllm   (large download, several minutes)[/]")
        if subprocess.call([uv, "pip", "install", "--python", str(self.venv), "vllm"]) != 0:
            raise RuntimeError_("vLLM installation failed")

    def healthy(self) -> bool:
        try:
            return httpx.get(f"{self.base_url}/models", timeout=2).status_code == 200
        except httpx.HTTPError:
            return False

    def served_models(self) -> list[str]:
        try:
            return [m["id"] for m in httpx.get(f"{self.base_url}/models", timeout=3).json()["data"]]
        except Exception:
            return []

    def has_model(self, model: ModelSpec) -> bool:
        """True if the HF weights are in the local cache (or a running server already serves them)."""
        if self.find_existing(model):
            return True
        hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
        d = hub / ("models--" + model.hf.replace("/", "--"))
        return d.exists() and any(d.glob("snapshots/*/*.safetensors"))

    def pull(self, model: ModelSpec, console: Console) -> None:
        hf = self.venv / "bin" / "hf"
        cli = hf if hf.exists() else self.venv / "bin" / "huggingface-cli"
        console.print(f"[dim]$ {cli.name} download {model.hf}[/]")
        if subprocess.call([str(cli), "download", model.hf]) != 0:
            raise RuntimeError_(f"failed to download {model.hf}")
        console.print(f"[green]✓[/] downloaded {model.hf}")

    def _running_pid(self) -> int | None:
        try:
            pid = int(self.pidfile.read_text())
            os.kill(pid, 0)
            return pid
        except (OSError, ValueError):
            return None

    def serve_command(self, model: ModelSpec) -> list[str]:
        port = self.base_url.rsplit(":", 1)[-1].split("/")[0]
        return [
            str(self.exe), "serve", model.hf,
            "--port", port,
            "--max-model-len", str(self.max_model_len),
            "--gpu-memory-utilization", str(self.gpu_util),
            "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
            "--served-model-name", model.id,
        ] + (["--enable-lora", "--lora-modules", f"{self.lora[0]}={self.lora[1]}"] if self.lora else [])

    def start(self, model: ModelSpec, console: Console | None = None, wait: bool = True, timeout: int = 300) -> None:
        if self.adopt_existing(model):
            if console:
                console.print(f"[dim]using running vLLM server at {self.base_url} ({self.served})[/]")
            return
        if self.healthy() and self._running_pid():
            self.stop()  # our server, different model loaded
            time.sleep(2)
        if not self.is_installed():
            raise RuntimeError_("vLLM is not installed. Run `yoda setup`.")
        self.logfile.parent.mkdir(parents=True, exist_ok=True)
        if console:
            console.print(f"[dim]starting vLLM with {model.hf} (log: {self.logfile})…[/]")
        log = self.logfile.open("ab")
        proc = subprocess.Popen(self.serve_command(model), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.pidfile.write_text(str(proc.pid))
        if not wait:
            return
        t0 = time.time()
        while time.time() - t0 < timeout:
            if proc.poll() is not None:
                raise RuntimeError_(f"vLLM exited with code {proc.returncode}; see {self.logfile}")
            if self.healthy():
                return
            time.sleep(2)
        raise RuntimeError_(f"vLLM did not become ready in {timeout}s; see {self.logfile}")

    def stop(self) -> None:
        pid = self._running_pid()
        if pid:
            try:
                os.killpg(pid, signal.SIGTERM)
            except OSError:
                os.kill(pid, signal.SIGTERM)
        self.pidfile.unlink(missing_ok=True)

    def chat_model(self, model: ModelSpec, *, temperature: float = 0.0, num_ctx: int = 8192):
        from langchain_openai import ChatOpenAI

        name = self.served_name(model)
        if self.lora and self.lora[0] in self.served_models():
            name = self.lora[0]  # the fine-tuned adapter, when this server has it loaded
        return ChatOpenAI(base_url=self.base_url, api_key="local", model=name,
                          temperature=temperature, max_tokens=2048, timeout=600)

    def served_name(self, model: ModelSpec) -> str:
        return self.served or model.id

