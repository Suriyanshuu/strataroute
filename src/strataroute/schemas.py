"""OpenAI-compatible request/response schemas and StrataRoute routing telemetry."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from strataroute.config import ModelTier


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = Field(
        default="auto",
        description="Use 'auto' for learned routing, or pin 'small', 'medium', 'large'.",
    )
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=256, ge=1, le=8192)
    stream: bool = False
    # StrataRoute extensions
    quality_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    router_policy: str | None = None
    bypass_cache: bool = False
    enable_cascade: bool | None = None
    client_id: str = "default"


class UsageInfo(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class RoutingMetadata(BaseModel):
    policy_used: str
    selected_tier: ModelTier
    final_tier: ModelTier
    model_id: str
    replica_id: str
    prefix_hash: str
    kv_cache_hit: bool = False
    semantic_cache_hit: bool = False
    semantic_similarity: float = 0.0
    p_small_succeeds: float
    p_medium_succeeds: float
    complexity_score: float
    escalated: bool = False
    escalation_reason: str | None = None
    ttft_ms: float
    total_latency_ms: float
    estimated_cost_usd: float
    baseline_large_cost_usd: float
    cost_saved_usd: float
    decision_latency_ms: float


class Choice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:16]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[Choice]
    usage: UsageInfo
    routing: RoutingMetadata


class RoutePreviewRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1)
    quality_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    router_policy: str | None = None


class RoutePreviewResponse(BaseModel):
    policy_used: str
    selected_tier: ModelTier
    model_id: str
    p_small_succeeds: float
    p_medium_succeeds: float
    complexity_score: float
    decision_latency_ms: float
    prefix_hash: str
    recommended_replica: str
    extracted_features: dict[str, Any]
