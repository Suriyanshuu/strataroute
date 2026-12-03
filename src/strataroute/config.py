"""Central configuration and model tier registry for StrataRoute."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelTier(StrEnum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class RouterPolicyType(StrEnum):
    ALWAYS_LARGE = "always_large"
    ALWAYS_SMALL = "always_small"
    HEURISTIC = "heuristic"
    CALIBRATED_ML = "calibrated_ml"
    LINUCB_BANDIT = "linucb_bandit"


class BackendMode(StrEnum):
    SIMULATOR = "simulator"
    GROQ = "groq"
    GEMINI = "gemini"
    OPENROUTER = "openrouter"
    HYBRID = "hybrid"


class TierSpec(BaseModel):
    """Specifications and economics for a model serving tier."""

    tier: ModelTier
    model_id: str
    input_cost_per_1m_tokens: float
    output_cost_per_1m_tokens: float
    base_ttft_ms: float
    tpot_ms: float
    kv_cache_ttft_speedup: float = Field(
        default=0.38,
        description="Multiplier applied to TTFT on KV-cache prefix hit (lower is faster).",
    )
    max_concurrent_slots: int = 8
    replica_ids: list[str] = Field(default_factory=list)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="STRATAROUTE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    backend_mode: BackendMode = BackendMode.SIMULATOR
    router_policy: RouterPolicyType = RouterPolicyType.CALIBRATED_ML

    # Calibrated routing thresholds:
    # P(small succeeds) >= quality_threshold -> SMALL
    # P(medium succeeds) >= medium_threshold -> MEDIUM
    # else -> LARGE
    quality_threshold: float = 0.72
    medium_threshold: float = 0.45

    enable_cascade: bool = True
    cascade_confidence_threshold: float = 0.58

    enable_semantic_cache: bool = True
    semantic_cache_threshold: float = 0.88
    semantic_cache_ttl_seconds: int = 1800
    semantic_cache_max_entries: int = 2048

    # Bounded-load consistent hashing factor (1 + epsilon) for KV-cache locality
    prefix_load_factor: float = 1.25
    prefix_virtual_nodes: int = 64

    # Rate limiting & circuit breaker
    rate_limit_rps: float = 120.0
    rate_limit_burst: int = 240
    circuit_breaker_failure_threshold: int = 5
    circuit_breaker_recovery_seconds: float = 20.0

    # Storage & artifacts
    redis_url: str = "redis://localhost:6379/0"
    artifact_dir: Path = Path("artifacts")

    # Model names (overridable via env)
    small_model: str = "llama-3.1-8b-instant"
    medium_model: str = "qwen-2.5-32b"
    large_model: str = "llama-3.3-70b-versatile"

    # External free-tier provider API keys (standard env names supported)
    groq_api_key: str = Field(default="", validation_alias="GROQ_API_KEY")
    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")
    openrouter_api_key: str = Field(default="", validation_alias="OPENROUTER_API_KEY")

    def build_tier_registry(self) -> dict[ModelTier, TierSpec]:
        """Return realistic cost & latency profiles for each serving tier."""
        return {
            ModelTier.SMALL: TierSpec(
                tier=ModelTier.SMALL,
                model_id=self.small_model,
                input_cost_per_1m_tokens=0.05,
                output_cost_per_1m_tokens=0.08,
                base_ttft_ms=55.0,
                tpot_ms=6.5,
                kv_cache_ttft_speedup=0.40,
                max_concurrent_slots=16,
                replica_ids=["small-gpu-0", "small-gpu-1", "small-gpu-2"],
            ),
            ModelTier.MEDIUM: TierSpec(
                tier=ModelTier.MEDIUM,
                model_id=self.medium_model,
                input_cost_per_1m_tokens=0.22,
                output_cost_per_1m_tokens=0.35,
                base_ttft_ms=135.0,
                tpot_ms=14.0,
                kv_cache_ttft_speedup=0.35,
                max_concurrent_slots=10,
                replica_ids=["medium-gpu-0", "medium-gpu-1", "medium-gpu-2"],
            ),
            ModelTier.LARGE: TierSpec(
                tier=ModelTier.LARGE,
                model_id=self.large_model,
                input_cost_per_1m_tokens=0.80,
                output_cost_per_1m_tokens=1.60,
                base_ttft_ms=290.0,
                tpot_ms=26.0,
                kv_cache_ttft_speedup=0.32,
                max_concurrent_slots=6,
                replica_ids=["large-gpu-0", "large-gpu-1"],
            ),
        }


def estimate_cost_usd(spec: TierSpec, prompt_tokens: int, completion_tokens: int) -> float:
    """Compute estimated USD inference cost for a request."""
    return (
        (prompt_tokens / 1_000_000.0) * spec.input_cost_per_1m_tokens
        + (completion_tokens / 1_000_000.0) * spec.output_cost_per_1m_tokens
    )
