"""Model catalog loaded from catalog.yaml."""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

import yaml
from pydantic import BaseModel


class ModelSpec(BaseModel):
    id: str
    family: str
    params_b: float
    ollama: str
    hf: str
    min_vram_gb: float
    min_ram_gb: float
    disk_gb: float
    context: int = 32768
    tool_calling: bool = True
    agent_mode: str = "auto"  # auto (quick path first, agent as fallback) | deep | fast
    quality: int = 3
    tok_s: dict[str, float] = {}
    experimental: bool = False


@lru_cache
def load_catalog() -> tuple[ModelSpec, ...]:
    text = resources.files("yoda.models").joinpath("catalog.yaml").read_text()
    return tuple(ModelSpec.model_validate(e) for e in yaml.safe_load(text))


def get_model(model_id: str) -> ModelSpec:
    for m in load_catalog():
        if model_id in (m.id, m.ollama, m.hf):
            return m
    raise KeyError(f"unknown model {model_id!r}. See `yoda models list`.")
