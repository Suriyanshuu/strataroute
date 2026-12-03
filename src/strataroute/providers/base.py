"""Base interfaces for LLM inference providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

from strataroute.config import TierSpec
from strataroute.schemas import ChatMessage


@dataclass(frozen=True)
class ProviderResult:
    content: str
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    total_latency_ms: float
    logprob_confidence: float | None = None


class BaseLLMProvider(ABC):
    provider_name: str = "base"

    @abstractmethod
    async def complete(
        self,
        messages: list[ChatMessage],
        spec: TierSpec,
        max_tokens: int = 256,
        temperature: float = 0.2,
        kv_cache_hit: bool = False,
        active_load: int = 1,
    ) -> ProviderResult:
        """Execute a non-streaming chat completion."""

    @abstractmethod
    async def stream(
        self,
        messages: list[ChatMessage],
        spec: TierSpec,
        max_tokens: int = 256,
        temperature: float = 0.2,
        kv_cache_hit: bool = False,
        active_load: int = 1,
    ) -> AsyncIterator[str]:
        """Yield incremental text deltas for SSE streaming."""
        yield ""
