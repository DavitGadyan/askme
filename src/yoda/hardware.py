"""Hardware detection: CPU, RAM, disk, GPUs."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import psutil


@dataclass
class GPU:
    name: str
    vram_gb: float
    vendor: str  # nvidia | apple | amd
    driver: str = ""


@dataclass
class HardwareProfile:
    os: str
    arch: str
    cpu_cores: int
    ram_gb: float
    ram_available_gb: float
    disk_free_gb: float
    gpus: list[GPU] = field(default_factory=list)
    apple_silicon: bool = False

    @property
    def nvidia(self) -> GPU | None:
        nv = [g for g in self.gpus if g.vendor == "nvidia"]
        return max(nv, key=lambda g: g.vram_gb) if nv else None

    @property
    def best_vram_gb(self) -> float:
        return max((g.vram_gb for g in self.gpus), default=0.0)

    def summary(self) -> str:
        gpu = ", ".join(f"{g.name} {g.vram_gb:.0f} GB" for g in self.gpus) or "none"
        return (
            f"{self.os}/{self.arch} · {self.cpu_cores} cores · RAM {self.ram_gb:.0f} GB "
            f"({self.ram_available_gb:.0f} free) · GPU: {gpu}"
        )


def _nvidia_gpus() -> list[GPU]:
    gpus: list[GPU] = []
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            driver = pynvml.nvmlSystemGetDriverVersion()
            driver = driver.decode() if isinstance(driver, bytes) else driver
            for i in range(pynvml.nvmlDeviceGetCount()):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(h)
                name = name.decode() if isinstance(name, bytes) else name
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                gpus.append(GPU(name=name, vram_gb=mem.total / 1024**3, vendor="nvidia", driver=driver))
        finally:
            pynvml.nvmlShutdown()
        return gpus
    except Exception:
        pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            ).stdout
            for line in out.strip().splitlines():
                name, mem, drv = [p.strip() for p in line.split(",")]
                gpus.append(GPU(name=name, vram_gb=float(mem) / 1024, vendor="nvidia", driver=drv))
        except Exception:
            pass
    return gpus


def detect(disk_path: Path | None = None) -> HardwareProfile:
    sysname = platform.system().lower()
    arch = platform.machine().lower()
    vm = psutil.virtual_memory()
    disk_path = disk_path or Path.home()
    try:
        disk_free = shutil.disk_usage(disk_path).free / 1024**3
    except OSError:
        disk_free = 0.0
    prof = HardwareProfile(
        os=sysname,
        arch="arm64" if arch in ("arm64", "aarch64") else arch,
        cpu_cores=psutil.cpu_count(logical=False) or os.cpu_count() or 1,
        ram_gb=vm.total / 1024**3,
        ram_available_gb=vm.available / 1024**3,
        disk_free_gb=disk_free,
    )
    if os.environ.get("YODA_FORCE_CPU") == "1":
        return prof
    prof.gpus.extend(_nvidia_gpus())
    if sysname == "darwin" and prof.arch == "arm64":
        prof.apple_silicon = True
        prof.gpus.append(GPU(name="Apple Silicon (unified)", vram_gb=prof.ram_gb * 0.75, vendor="apple"))
    return prof
