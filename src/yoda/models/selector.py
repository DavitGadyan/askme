"""Pick a runtime + model for the detected hardware and rank alternatives."""

from __future__ import annotations

from dataclasses import dataclass

from yoda.hardware import HardwareProfile
from yoda.models.catalog import ModelSpec, get_model, load_catalog


@dataclass
class Plan:
    runtime: str  # vllm | ollama
    model: ModelSpec
    agent_mode: str
    device: str  # gpu | cpu
    reason: str


def vllm_supported(hw: HardwareProfile) -> bool:
    nv = hw.nvidia
    return hw.os == "linux" and hw.arch == "x86_64" and nv is not None and nv.vram_gb >= 8


def select(hw: HardwareProfile) -> Plan:
    nv = hw.nvidia
    if nv and nv.vram_gb >= 8:
        m = get_model("qwen2.5-7b")
        if vllm_supported(hw):
            return Plan("vllm", m, m.agent_mode, "gpu", f"{nv.name} ({nv.vram_gb:.0f} GB): Qwen 7B on vLLM")
        return Plan("ollama", m, m.agent_mode, "gpu", f"{nv.name}: Qwen 7B on Ollama (vLLM is Linux-only)")
    if nv and nv.vram_gb >= 4:
        m = get_model("qwen2.5-3b")
        return Plan("ollama", m, m.agent_mode, "gpu", f"{nv.name} ({nv.vram_gb:.0f} GB): small GPU, Qwen 3B")
    if hw.apple_silicon:
        m = get_model("qwen2.5-7b" if hw.ram_gb >= 16 else "qwen2.5-3b")
        return Plan("ollama", m, m.agent_mode, "gpu", f"Apple Silicon, {hw.ram_gb:.0f} GB unified memory")
    if hw.ram_gb >= 15:
        mid = "qwen2.5-3b"
    elif hw.ram_gb >= 7.5:
        mid = "qwen2.5-1.5b"
    else:
        mid = "qwen2.5-0.5b"
    m = get_model(mid)
    return Plan("ollama", m, m.agent_mode, "cpu", f"CPU only, {hw.ram_gb:.0f} GB RAM")


@dataclass
class Suggestion:
    model: ModelSpec
    fit: str  # fits | tight | too big
    device: str
    tok_s: float
    est_answer_s: float
    tag: str = ""  # recommended | lighter | heavier


def _estimate_tok_s(m: ModelSpec, hw: HardwareProfile, device: str) -> float:
    if device == "gpu":
        base = m.tok_s.get("gpu", 30)
        vram = hw.best_vram_gb
        return base * (1.3 if vram >= 16 else 1.0 if vram >= 8 else 0.7) * (0.6 if hw.apple_silicon else 1.0)
    return m.tok_s.get("cpu8", 3) * (max(hw.cpu_cores, 1) / 8) ** 0.6  # memory-bandwidth bound: sublinear


def suggest(hw: HardwareProfile) -> list[Suggestion]:
    plan = select(hw)
    out: list[Suggestion] = []
    for m in load_catalog():
        if hw.best_vram_gb > 0:
            device, need, have = "gpu", m.min_vram_gb, hw.best_vram_gb
            if need > have:  # fall back to CPU RAM
                device, need, have = "cpu", m.min_ram_gb, hw.ram_available_gb
        else:
            device, need, have = "cpu", m.min_ram_gb, hw.ram_available_gb
        ratio = need / have if have else 99
        fit = "fits" if ratio <= 0.85 else "tight" if ratio <= 1.0 else "too big"
        tps = _estimate_tok_s(m, hw, device)
        prompt_s = 1500 / (tps * (8 if device == "gpu" else 4))  # prompt processing ~ faster than decode
        est = 300 / tps + prompt_s
        if m.agent_mode == "deep":
            est *= 2.5  # ~3 tool round trips
        elif m.agent_mode == "auto":
            est *= 1.2  # mostly the quick path, sometimes the agent
        out.append(Suggestion(m, fit, device, tps, est))
    fitting = [s for s in out if s.fit != "too big" and not s.model.experimental]
    for s in out:
        if s.model.id == plan.model.id:
            s.tag = "recommended"
    smaller = [s for s in fitting if s.model.params_b < plan.model.params_b]
    if smaller:
        max(smaller, key=lambda s: s.model.params_b).tag = "lighter"
    bigger = [s for s in fitting if s.model.params_b > plan.model.params_b and s.fit == "fits"]
    if bigger:
        max(bigger, key=lambda s: (s.model.quality, s.model.params_b)).tag = "heavier"
    return out
