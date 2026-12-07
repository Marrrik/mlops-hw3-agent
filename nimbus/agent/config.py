"""Versioned agent configuration (configs/*.yaml) and process settings (environment)."""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(os.environ.get("APP_ROOT", Path(__file__).resolve().parents[2]))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LLMConfig(_Strict):
    model: str
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = 7
    max_output_tokens: int = 512
    extra_body: dict = Field(default_factory=dict)
    connect_timeout_s: float = 5.0
    first_token_timeout_s: float = 30.0
    idle_timeout_s: float = 20.0
    call_timeout_s: float = 60.0
    max_retries: int = 2
    backoff_base_s: float = 0.5
    backoff_max_s: float = 8.0
    max_concurrent_calls: int = 8


class PricingConfig(_Strict):
    kind: Literal["provider_price", "assumption", "unavailable"] = "unavailable"
    currency: str = "USD"
    input_per_1m: float | None = None
    output_per_1m: float | None = None
    source: str = ""
    date: str = ""


class RetrievalConfig(_Strict):
    mode: Literal["dense", "hybrid"] = "dense"
    auto: bool = True
    top_k: int = 4
    candidate_k: int = 12
    min_dense_score: float = 0.0
    rrf_k: int = 60
    injection_policy: Literal["warn", "drop"] = "warn"


class IndexConfig(_Strict):
    embedding_provider: Literal["fastembed", "hash"] = "fastembed"
    embedding_model: str = "intfloat/multilingual-e5-large"
    chunk_max_chars: int = 500
    chunk_overlap_sentences: int = 1
    corpus_path: str = "data/knowledge.jsonl"


class MemoryConfig(_Strict):
    top_k: int = 5
    min_score: float = 0.0


class ContextConfig(_Strict):
    max_input_tokens: int = 6000
    history_max_turns: int = 6
    kb_max_tokens: int = 2200
    memory_max_tokens: int = 400
    chars_per_token: float = 2.5


class LimitsConfig(_Strict):
    max_llm_calls: int = 5
    max_tool_calls: int = 6
    max_identical_tool_calls: int = 1
    max_blocked_tool_calls: int = 2
    request_deadline_s: float = 90.0
    max_user_message_chars: int = 4000
    max_concurrent_requests: int = 8
    queue_timeout_s: float = 10.0
    max_total_output_tokens: int = 1500


class AgentConfig(_Strict):
    name: str
    description: str = ""
    prompt: str
    tools: list[str]
    llm: LLMConfig
    pricing: PricingConfig = Field(default_factory=PricingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)


def sha(text: str, n: int = 8) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


@dataclass
class LoadedConfig:
    cfg: AgentConfig
    prompt_text: str
    prompt_version: str
    config_version: str

    @property
    def name(self) -> str:
        return self.cfg.name


_NAME_RE = re.compile(r"^[a-z0-9_\-]{1,40}$")


def load_config(name: str, configs_dir: Path | None = None, prompts_dir: Path | None = None,
                model_override: str | None = None) -> LoadedConfig:
    if not _NAME_RE.match(name):
        raise ValueError(f"bad config name: {name!r}")
    configs_dir = configs_dir or ROOT / "configs"
    prompts_dir = prompts_dir or ROOT / "prompts"
    raw = yaml.safe_load((configs_dir / f"{name}.yaml").read_text(encoding="utf-8"))
    if model_override:
        raw.setdefault("llm", {})["model"] = model_override
    cfg = AgentConfig.model_validate(raw)
    prompt_text = (prompts_dir / f"{cfg.prompt}.md").read_text(encoding="utf-8").strip()
    from .tools import tool_schema_version  # local import: tools depend on config types

    prompt_version = f"{cfg.prompt}@{sha(prompt_text)}"
    canon = json.dumps(cfg.model_dump(), sort_keys=True, ensure_ascii=False)
    config_version = f"{cfg.name}@{sha(canon + prompt_text + tool_schema_version())}"
    return LoadedConfig(cfg=cfg, prompt_text=prompt_text, prompt_version=prompt_version,
                        config_version=config_version)


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


@dataclass
class Settings:
    database_url: str = "postgresql://nimbus:nimbus@localhost:5432/agent"
    db_schema: str = "public"
    qdrant_url: str = "http://localhost:6333"
    qdrant_prefix: str = "nimbus_"
    domain_url: str = "http://localhost:8001"
    domain_service_token: str = "dev-domain-service-token"
    llm_base_url: str = "http://localhost:8100/v1"
    llm_api_key: str = ""
    llm_model_override: str | None = None
    agent_config: str = "baseline"
    admin_token: str = "dev-admin-token"
    user_tokens: dict[str, str] = field(default_factory=dict)  # token -> user_id (namespace "default")
    traces_dir: str = "/data/traces"
    otlp_endpoint: str | None = None
    embedding_cache: str = "/models"
    app_version: str = "dev"
    state_path: str = str(ROOT / "data" / "service_state.json")
    configs_dir: str = str(ROOT / "configs")
    prompts_dir: str = str(ROOT / "prompts")
    embedding_provider_override: str | None = None
    allow_admin_restart: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        tokens: dict[str, str] = {}
        for user in ("alice", "anton", "olga", "boris"):
            tok = _env(f"TOKEN_{user.upper()}")
            if tok:
                tokens[tok] = user
        for pair in (_env("USER_TOKENS", "") or "").split(","):
            if ":" in pair:
                user, tok = pair.split(":", 1)
                tokens[tok.strip()] = user.strip()
        return cls(
            database_url=_env("DATABASE_URL", cls.database_url),
            db_schema=_env("DB_SCHEMA", "public"),
            qdrant_url=_env("QDRANT_URL", cls.qdrant_url),
            qdrant_prefix=_env("QDRANT_PREFIX", "nimbus_"),
            domain_url=_env("DOMAIN_URL", cls.domain_url),
            domain_service_token=_env("DOMAIN_SERVICE_TOKEN", cls.domain_service_token),
            llm_base_url=_env("LLM_BASE_URL", cls.llm_base_url),
            llm_api_key=_env("LLM_API_KEY", ""),
            llm_model_override=_env("LLM_MODEL"),
            agent_config=_env("AGENT_CONFIG", "baseline"),
            admin_token=_env("ADMIN_TOKEN", cls.admin_token),
            user_tokens=tokens,
            traces_dir=_env("TRACES_DIR", "/data/traces"),
            otlp_endpoint=_env("OTLP_ENDPOINT"),
            embedding_cache=_env("EMBEDDING_CACHE", "/models"),
            app_version=_env("APP_VERSION", "dev"),
            state_path=_env("SERVICE_STATE_PATH", str(ROOT / "data" / "service_state.json")),
            configs_dir=_env("CONFIGS_DIR", str(ROOT / "configs")),
            prompts_dir=_env("PROMPTS_DIR", str(ROOT / "prompts")),
            embedding_provider_override=_env("EMBEDDING_PROVIDER"),
        )

    def load(self, name: str | None = None) -> LoadedConfig:
        loaded = load_config(name or self.agent_config, Path(self.configs_dir), Path(self.prompts_dir),
                             self.llm_model_override)
        if self.embedding_provider_override:
            loaded.cfg.index.embedding_provider = self.embedding_provider_override  # tests only
        return loaded
