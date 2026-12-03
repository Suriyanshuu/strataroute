"""Free-tier cloud LLM provider adapters: Groq, Google Gemini, and OpenRouter."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator

import httpx

from strataroute.config import ModelTier, TierSpec
from strataroute.ml.features import estimate_token_count
from strataroute.providers.base import BaseLLMProvider, ProviderResult
from strataroute.schemas import ChatMessage


class OpenAICompatibleProvider(BaseLLMProvider):
    """Async OpenAI-compatible HTTP provider used for Groq and OpenRouter free tiers."""

    def __init__(
        self,
        provider_name: str,
        base_url: str,
        api_key: str,
        tier_model_overrides: dict[ModelTier, str] | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout_seconds: float = 45.0,
    ) -> None:
        self.provider_name = provider_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.tier_model_overrides = tier_model_overrides or {}
        self.extra_headers = extra_headers or {}
        self.timeout_seconds = timeout_seconds

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        headers.update(self.extra_headers)
        return headers

    def _resolve_model(self, spec: TierSpec) -> str:
        return self.tier_model_overrides.get(spec.tier, spec.model_id)

    async def complete(
        self,
        messages: list[ChatMessage],
        spec: TierSpec,
        max_tokens: int = 256,
        temperature: float = 0.2,
        kv_cache_hit: bool = False,
        active_load: int = 1,
    ) -> ProviderResult:
        model = self._resolve_model(spec)
        payload = {
            "model": model,
            "messages": [m.model_dump() for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        total_ms = (time.perf_counter() - t0) * 1000.0

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        prompt_toks = int(
            usage.get("prompt_tokens") or estimate_token_count(" ".join(m.content for m in messages))
        )
        comp_toks = int(usage.get("completion_tokens") or estimate_token_count(content))

        return ProviderResult(
            content=content,
            model_id=model,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            ttft_ms=round(total_ms * 0.35, 2),
            total_latency_ms=round(total_ms, 2),
            logprob_confidence=None,
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        spec: TierSpec,
        max_tokens: int = 256,
        temperature: float = 0.2,
        kv_cache_hit: bool = False,
        active_load: int = 1,
    ) -> AsyncIterator[str]:
        model = self._resolve_model(spec)
        payload = {
            "model": model,
            "messages": [m.model_dump() for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        async with (
            httpx.AsyncClient(timeout=self.timeout_seconds) as client,
            client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                body = line[6:].strip()
                if body == "[DONE]":
                    break
                chunk = json.loads(body)
                delta = chunk["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield delta


class GroqProvider(OpenAICompatibleProvider):
    """Groq Cloud free-tier provider (Llama 3.1 8B / Qwen 32B / Llama 3.3 70B)."""

    def __init__(self, api_key: str) -> None:
        super().__init__(
            provider_name="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
            tier_model_overrides={
                ModelTier.SMALL: "llama-3.1-8b-instant",
                ModelTier.MEDIUM: "qwen-qwq-32b",
                ModelTier.LARGE: "llama-3.3-70b-versatile",
            },
        )


class OpenRouterProvider(OpenAICompatibleProvider):
    """OpenRouter free-tier provider."""

    def __init__(self, api_key: str) -> None:
        super().__init__(
            provider_name="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            tier_model_overrides={
                ModelTier.SMALL: "meta-llama/llama-3.2-3b-instruct:free",
                ModelTier.MEDIUM: "mistralai/mistral-7b-instruct:free",
                ModelTier.LARGE: "meta-llama/llama-3.3-70b-instruct:free",
            },
            extra_headers={
                "HTTP-Referer": "https://github.com/strataroute/strataroute",
                "X-Title": "StrataRoute LLM Inference Gateway",
            },
        )


class GeminiProvider(BaseLLMProvider):
    """Google Gemini AI Studio free-tier provider (Flash-Lite / Flash / Pro)."""

    provider_name = "gemini"

    def __init__(self, api_key: str, timeout_seconds: float = 45.0) -> None:
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.tier_models = {
            ModelTier.SMALL: "gemini-2.0-flash-lite",
            ModelTier.MEDIUM: "gemini-2.0-flash",
            ModelTier.LARGE: "gemini-2.5-pro-exp-03-25",
        }

    def _to_gemini_payload(
        self, messages: list[ChatMessage], max_tokens: int, temperature: float
    ) -> dict:
        system_parts = [m.content for m in messages if m.role == "system"]
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": m.content}],
            }
            for m in messages
            if m.role != "system"
        ]
        payload: dict = {
            "contents": contents or [{"role": "user", "parts": [{"text": "Hello"}]}],
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
        return payload

    async def complete(
        self,
        messages: list[ChatMessage],
        spec: TierSpec,
        max_tokens: int = 256,
        temperature: float = 0.2,
        kv_cache_hit: bool = False,
        active_load: int = 1,
    ) -> ProviderResult:
        model = self.tier_models.get(spec.tier, "gemini-2.0-flash")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = self._to_gemini_payload(messages, max_tokens, temperature)

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                url,
                headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        total_ms = (time.perf_counter() - t0) * 1000.0

        candidates = data.get("candidates", [])
        text = candidates[0]["content"]["parts"][0]["text"] if candidates else ""
        usage = data.get("usageMetadata", {})
        prompt_toks = int(
            usage.get("promptTokenCount")
            or estimate_token_count(" ".join(m.content for m in messages))
        )
        comp_toks = int(usage.get("candidatesTokenCount") or estimate_token_count(text))

        return ProviderResult(
            content=text,
            model_id=model,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            ttft_ms=round(total_ms * 0.38, 2),
            total_latency_ms=round(total_ms, 2),
            logprob_confidence=None,
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        spec: TierSpec,
        max_tokens: int = 256,
        temperature: float = 0.2,
        kv_cache_hit: bool = False,
        active_load: int = 1,
    ) -> AsyncIterator[str]:
        res = await self.complete(
            messages, spec, max_tokens=max_tokens, temperature=temperature
        )
        for token in res.content.split(" "):
            yield token + " "
