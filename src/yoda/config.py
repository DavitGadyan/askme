"""Configuration: global (~/.yoda/config.toml) merged with workspace (.yoda/config.toml) and YODA_* env."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

import tomli_w
from pydantic import BaseModel, Field


def yoda_home() -> Path:
    return Path(os.environ.get("YODA_HOME", Path.home() / ".yoda")).expanduser()


class ModelConfig(BaseModel):
    id: str | None = None  # catalog id, e.g. qwen2.5-7b
    runtime: str | None = None  # vllm | ollama | openai
    base_url: str | None = None  # override endpoint
    name: str | None = None  # served model name for openai-compatible endpoints
    agent_mode: str | None = None  # deep | fast
    temperature: float = 0.0
    num_ctx: int = 8192


class IngestConfig(BaseModel):
    max_rows: int = 5_000_000
    chunk_rows: int = 50_000
    mongo_sample: int = 1000
    mode: str = "snapshot"  # snapshot | attach


class ScanConfig(BaseModel):
    max_depth: int = 6
    max_file_gb: float = 2.0
    max_matches: int = 20_000
    roots: list[str] = Field(default_factory=list)


class AgentConfig(BaseModel):
    max_rows_in_context: int = 40
    max_chars_in_context: int = 4000
    sql_retries: int = 3


class GatewayConfig(BaseModel):
    """Guardrails applied to every model call. See specs/gateway.md."""

    enabled: bool = True
    injection: bool = True        # block prompt injection; neutralise instruction-like text in data
    write_intent: bool = True     # refuse requests to change or delete data
    topic: bool = True            # refuse clearly off-topic or harmful requests
    secrets: bool = True          # redact passwords, keys and connection strings in prompts and answers
    pii: str = "mask"             # card numbers, national IDs, IBANs in answers: mask | allow | block
    contact_pii: str = "allow"    # emails and phone numbers in answers: allow | mask
    grounding: bool = True        # flag figures in an answer that no query result contains
    intent_check: str = "auto"    # ask the model to classify each question: auto (deep mode only) | on | off
    max_input_chars: int = 4000
    rate_per_min: int = 60        # 0 = unlimited
    log: bool = True              # write decisions to .yoda/gateway.log (never the secret itself)
    port: int = 8787              # `yoda gateway serve`


class LearnConfig(BaseModel):
    """Learning from feedback. See specs/learning.md."""

    enabled: bool = True
    examples: int = 3             # verified examples added to a prompt
    min_similarity: float = 0.5   # how close a past question must be to count as an example (0..1)
    followup_similarity: float = 0.75  # stricter inside a conversation, where the previous query is the context
    usage_boost: float = 0.15     # how strongly table usage re-ranks schema search
    min_train_examples: int = 50
    adapter: str | None = None    # active fine-tuned adapter name, set by `yoda train use`


class WebConfig(BaseModel):
    port: int = 8765


class Settings(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    scan: ScanConfig = Field(default_factory=ScanConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    gateway: GatewayConfig = Field(default_factory=GatewayConfig)
    learn: LearnConfig = Field(default_factory=LearnConfig)
    web: WebConfig = Field(default_factory=WebConfig)


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_toml(path: Path) -> dict:
    if path.exists():
        with path.open("rb") as f:
            return tomllib.load(f)
    return {}


class Workspace:
    """A directory that holds a `.yoda/` folder with the warehouse, agent files and logs."""

    def __init__(self, root: Path | str | None = None):
        self.root = Path(root or os.environ.get("YODA_WORKSPACE") or Path.cwd()).expanduser().resolve()
        self.dir = self.root / ".yoda"

    @property
    def warehouse_path(self) -> Path:
        return self.dir / "warehouse.duckdb"

    @property
    def agent_dir(self) -> Path:
        return self.dir / "agent"

    @property
    def reports_dir(self) -> Path:
        return self.agent_dir / "reports"

    @property
    def memories_dir(self) -> Path:
        return self.agent_dir / "memories"

    @property
    def history_path(self) -> Path:
        return self.dir / "history"

    @property
    def audit_path(self) -> Path:
        return self.dir / "audit.log"

    @property
    def config_path(self) -> Path:
        return self.dir / "config.toml"

    @property
    def evals_dir(self) -> Path:
        return self.dir / "evals"

    @property
    def feedback_path(self) -> Path:
        return self.dir / "feedback.sqlite"

    @property
    def datasets_dir(self) -> Path:
        return self.dir / "datasets"

    @property
    def gateway_log_path(self) -> Path:
        return self.dir / "gateway.log"

    def exists(self) -> bool:
        return self.dir.exists()

    def ensure(self) -> "Workspace":
        for d in (self.dir, self.agent_dir, self.reports_dir, self.memories_dir):
            d.mkdir(parents=True, exist_ok=True)
        mem = self.memories_dir / "AGENTS.md"
        if not mem.exists():
            mem.write_text(
                "# Business glossary & facts\n\n"
                "Facts here are loaded into every conversation. Add with `/memory add ...`.\n\n"
            )
        return self


def global_config_path() -> Path:
    return yoda_home() / "config.toml"


def _env_overrides() -> dict:
    """YODA_MODEL__ID=qwen2.5-3b style overrides."""
    out: dict[str, Any] = {}
    for key, val in os.environ.items():
        if not key.startswith("YODA_") or "__" not in key:
            continue
        section, _, field = key[5:].lower().partition("__")
        out.setdefault(section, {})[field] = val
    return out


def load_settings(ws: Workspace | None = None) -> Settings:
    data = _read_toml(global_config_path())
    if ws is not None:
        data = _deep_merge(data, _read_toml(ws.config_path))
    data = _deep_merge(data, _env_overrides())
    return Settings.model_validate(data)


def save_setting(key: str, value: Any, *, ws: Workspace | None = None) -> Path:
    """Set dotted key (e.g. model.id) in the workspace config if ws given else global config."""
    path = ws.config_path if ws is not None else global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _read_toml(path)
    section, _, field = key.partition(".")
    if not field:
        raise ValueError("key must look like section.field, e.g. model.id")
    if section not in Settings.model_fields:
        raise ValueError(f"unknown section {section!r}")
    sect_model = Settings.model_fields[section].annotation
    if field not in sect_model.model_fields:  # type: ignore[union-attr]
        raise ValueError(f"unknown key {key!r}")
    if value is None:
        data.get(section, {}).pop(field, None)
    else:
        data.setdefault(section, {})[field] = _coerce(value)
    Settings.model_validate(data)  # validate
    path.write_text(tomli_w.dumps(data))
    return path


def _coerce(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value
