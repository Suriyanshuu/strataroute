"""End-to-end request orchestrator combining routing, caching, scheduling, and cascading."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from strataroute.cache.prefix_router import PrefixAwareHashRing
from strataroute.cache.semantic import SemanticCache
from strataroute.config import (
    BackendMode,
    ModelTier,
    RouterPolicyType,
    Settings,
    TierSpec,
    estimate_cost_usd,
)
from strataroute.gateway.resilience import (
    AsyncCircuitBreaker,
    RateLimitExceededError,
    TokenBucketRateLimiter,
)
from strataroute.gateway.telemetry import GatewayMetrics, RollingStats
from strataroute.ml.cascade import evaluate_response_confidence
from strataroute.ml.dataset import generate_benchmark_dataset
from strataroute.ml.features import compute_prefix_hash, format_feature_summary
from strataroute.ml.router import (
    AlwaysLargeRouter,
    AlwaysSmallRouter,
    BaseRouter,
    CalibratedMLRouter,
    HeuristicLengthRouter,
    LinUCBBanditRouter,
    RoutingDecision,
)
from strataroute.providers.base import BaseLLMProvider, ProviderResult
from strataroute.providers.cloud import GeminiProvider, GroqProvider, OpenRouterProvider
from strataroute.providers.simulator import CalibratedSimulatorProvider
from strataroute.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    RoutePreviewRequest,
    RoutePreviewResponse,
    RoutingMetadata,
    UsageInfo,
)


class GatewayOrchestrator:
    """Core StrataRoute runtime coordinating ML routing, KV-aware scheduling, and resilience."""

    def __init__(
        self,
        settings: Settings | None = None,
        provider: BaseLLMProvider | None = None,
        sleep_scale: float = 0.04,
    ) -> None:
        self.settings = settings or Settings()
        self.tiers: dict[ModelTier, TierSpec] = self.settings.build_tier_registry()
        self.metrics = GatewayMetrics()
        self.rolling_stats = RollingStats()

        self.rate_limiter = TokenBucketRateLimiter(
            rate_per_sec=self.settings.rate_limit_rps,
            burst=self.settings.rate_limit_burst,
        )
        self.circuit_breakers: dict[ModelTier, AsyncCircuitBreaker] = {
            tier: AsyncCircuitBreaker(
                name=f"tier-{tier.value}",
                failure_threshold=self.settings.circuit_breaker_failure_threshold,
                recovery_timeout_seconds=self.settings.circuit_breaker_recovery_seconds,
            )
            for tier in ModelTier
        }
        self.hash_rings: dict[ModelTier, PrefixAwareHashRing] = {
            tier: PrefixAwareHashRing(
                replicas=spec.replica_ids,
                load_factor=self.settings.prefix_load_factor,
                virtual_nodes=self.settings.prefix_virtual_nodes,
            )
            for tier, spec in self.tiers.items()
        }
        self.semantic_cache = SemanticCache(
            similarity_threshold=self.settings.semantic_cache_threshold,
            ttl_seconds=self.settings.semantic_cache_ttl_seconds,
            max_entries=self.settings.semantic_cache_max_entries,
            redis_url=self.settings.redis_url if self.settings.enable_semantic_cache else None,
        )

        self.routers: dict[str, BaseRouter] = self._init_routers()
        self.provider: BaseLLMProvider = provider or self._build_provider(sleep_scale=sleep_scale)
        self.fallback_simulator = CalibratedSimulatorProvider(sleep_scale=sleep_scale)

    def _init_routers(self) -> dict[str, BaseRouter]:
        model_path: Path = self.settings.artifact_dir / "router_model.joblib"
        if model_path.exists():
            ml_router = CalibratedMLRouter.load(model_path)
        else:
            examples = generate_benchmark_dataset(n_samples=1200, seed=42)
            ml_router = CalibratedMLRouter()
            ml_router.fit(examples[:900], examples[900:])

        bandit = LinUCBBanditRouter(alpha=0.25, cost_lambda=0.22)
        bandit.warm_start(generate_benchmark_dataset(n_samples=600, seed=7))

        return {
            RouterPolicyType.ALWAYS_LARGE.value: AlwaysLargeRouter(),
            RouterPolicyType.ALWAYS_SMALL.value: AlwaysSmallRouter(),
            RouterPolicyType.HEURISTIC.value: HeuristicLengthRouter(),
            RouterPolicyType.CALIBRATED_ML.value: ml_router,
            RouterPolicyType.LINUCB_BANDIT.value: bandit,
        }

    def _build_provider(self, sleep_scale: float) -> BaseLLMProvider:
        mode = self.settings.backend_mode
        if mode == BackendMode.GROQ and self.settings.groq_api_key:
            return GroqProvider(api_key=self.settings.groq_api_key)
        if mode == BackendMode.GEMINI and self.settings.gemini_api_key:
            return GeminiProvider(api_key=self.settings.gemini_api_key)
        if mode == BackendMode.OPENROUTER and self.settings.openrouter_api_key:
            return OpenRouterProvider(api_key=self.settings.openrouter_api_key)
        if mode == BackendMode.HYBRID:
            if self.settings.groq_api_key:
                return GroqProvider(api_key=self.settings.groq_api_key)
            if self.settings.gemini_api_key:
                return GeminiProvider(api_key=self.settings.gemini_api_key)
            if self.settings.openrouter_api_key:
                return OpenRouterProvider(api_key=self.settings.openrouter_api_key)
        return CalibratedSimulatorProvider(sleep_scale=sleep_scale)

    def _select_router(self, policy_override: str | None) -> BaseRouter:
        key = policy_override or self.settings.router_policy.value
        return self.routers.get(key, self.routers[RouterPolicyType.CALIBRATED_ML.value])

    def _resolve_initial_decision(
        self,
        messages: list[ChatMessage],
        model_param: str = "auto",
        quality_threshold: float | None = None,
        router_policy: str | None = None,
    ) -> RoutingDecision:
        router = self._select_router(router_policy)
        q_thresh = (
            quality_threshold if quality_threshold is not None else self.settings.quality_threshold
        )
        decision = router.route(
            messages,
            quality_threshold=q_thresh,
            medium_threshold=self.settings.medium_threshold,
        )

        # Allow explicit tier pinning via model="small" | "medium" | "large"
        lowered = model_param.lower().strip()
        if lowered in {ModelTier.SMALL.value, ModelTier.MEDIUM.value, ModelTier.LARGE.value}:
            pinned = ModelTier(lowered)
            decision = RoutingDecision(
                policy_used=f"pinned:{pinned.value}",
                selected_tier=pinned,
                p_small_succeeds=decision.p_small_succeeds,
                p_medium_succeeds=decision.p_medium_succeeds,
                complexity_score=decision.complexity_score,
                decision_latency_ms=decision.decision_latency_ms,
                features=decision.features,
            )
        return decision

    def preview_route(self, req: RoutePreviewRequest) -> RoutePreviewResponse:
        decision = self._resolve_initial_decision(
            messages=req.messages,
            quality_threshold=req.quality_threshold,
            router_policy=req.router_policy,
        )
        prefix_hash = compute_prefix_hash(req.messages)
        ring = self.hash_rings[decision.selected_tier]
        replica = ring.preview_replica(prefix_hash)
        spec = self.tiers[decision.selected_tier]
        return RoutePreviewResponse(
            policy_used=decision.policy_used,
            selected_tier=decision.selected_tier,
            model_id=spec.model_id,
            p_small_succeeds=decision.p_small_succeeds,
            p_medium_succeeds=decision.p_medium_succeeds,
            complexity_score=decision.complexity_score,
            decision_latency_ms=round(decision.decision_latency_ms, 3),
            prefix_hash=prefix_hash,
            recommended_replica=replica,
            extracted_features=format_feature_summary(decision.features),
        )

    async def _invoke_tier(
        self,
        tier: ModelTier,
        messages: list[ChatMessage],
        prefix_hash: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[ProviderResult, str, bool]:
        spec = self.tiers[tier]
        ring = self.hash_rings[tier]
        selection = ring.acquire(prefix_hash)
        self.metrics.active_queue_depth.labels(tier=tier.value).set(ring.total_active_load())

        try:
            breaker = self.circuit_breakers[tier]

            async def _call() -> ProviderResult:
                return await self.provider.complete(
                    messages=messages,
                    spec=spec,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    kv_cache_hit=selection.kv_cache_hit,
                    active_load=selection.replica_active_load,
                )

            try:
                result = await breaker.execute(_call)
            except Exception:
                # Graceful degradation to calibrated simulator in hybrid mode if cloud quota hits 429
                if self.settings.backend_mode == BackendMode.HYBRID:
                    result = await self.fallback_simulator.complete(
                        messages=messages,
                        spec=spec,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        kv_cache_hit=selection.kv_cache_hit,
                        active_load=selection.replica_active_load,
                    )
                else:
                    raise
        finally:
            ring.release(selection.replica_id)
            self.metrics.active_queue_depth.labels(tier=tier.value).set(ring.total_active_load())

        self.metrics.kv_cache_events.labels(
            tier=tier.value,
            event="hit" if selection.kv_cache_hit else "miss",
        ).inc()

        return result, selection.replica_id, selection.kv_cache_hit

    async def complete(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        if not self.rate_limiter.allow(req.client_id):
            raise RateLimitExceededError(f"Rate limit exceeded for client '{req.client_id}'.")

        prefix_hash = compute_prefix_hash(req.messages)
        decision = self._resolve_initial_decision(
            messages=req.messages,
            model_param=req.model,
            quality_threshold=req.quality_threshold,
            router_policy=req.router_policy,
        )
        self.metrics.router_decision_seconds.labels(policy=decision.policy_used).observe(
            decision.decision_latency_ms / 1000.0
        )

        # 1. Semantic Cache Lookup
        if self.settings.enable_semantic_cache and not req.bypass_cache:
            hit = self.semantic_cache.lookup(req.messages)
            if hit is not None:
                self.metrics.semantic_cache_events.labels(event="hit").inc()
                final_tier = ModelTier(hit.tier)
                baseline_cost = estimate_cost_usd(
                    self.tiers[ModelTier.LARGE], hit.prompt_tokens, hit.completion_tokens
                )
                self.metrics.cost_saved_usd_total.inc(baseline_cost)
                self.metrics.requests_total.labels(
                    policy=decision.policy_used,
                    selected_tier=decision.selected_tier.value,
                    final_tier=final_tier.value,
                    status="cache_hit",
                ).inc()
                self.rolling_stats.record(
                    policy=decision.policy_used,
                    selected_tier=decision.selected_tier.value,
                    final_tier=final_tier.value,
                    model_id=hit.model_id,
                    replica_id="semantic-cache",
                    ttft_ms=1.2,
                    e2e_ms=1.5,
                    cost_usd=0.0,
                    baseline_cost_usd=baseline_cost,
                    semantic_hit=True,
                    kv_hit=False,
                    escalated=False,
                    p_small=decision.p_small_succeeds,
                )
                return ChatCompletionResponse(
                    model=hit.model_id,
                    choices=[
                        Choice(message=ChatMessage(role="assistant", content=hit.response_text))
                    ],
                    usage=UsageInfo(
                        prompt_tokens=hit.prompt_tokens,
                        completion_tokens=hit.completion_tokens,
                        total_tokens=hit.prompt_tokens + hit.completion_tokens,
                    ),
                    routing=RoutingMetadata(
                        policy_used=decision.policy_used,
                        selected_tier=decision.selected_tier,
                        final_tier=final_tier,
                        model_id=hit.model_id,
                        replica_id="semantic-cache",
                        prefix_hash=prefix_hash,
                        kv_cache_hit=False,
                        semantic_cache_hit=True,
                        semantic_similarity=hit.similarity,
                        p_small_succeeds=decision.p_small_succeeds,
                        p_medium_succeeds=decision.p_medium_succeeds,
                        complexity_score=decision.complexity_score,
                        escalated=False,
                        ttft_ms=1.2,
                        total_latency_ms=1.5,
                        estimated_cost_usd=0.0,
                        baseline_large_cost_usd=round(baseline_cost, 7),
                        cost_saved_usd=round(baseline_cost, 7),
                        decision_latency_ms=round(decision.decision_latency_ms, 3),
                    ),
                )
            self.metrics.semantic_cache_events.labels(event="miss").inc()

        # 2. Primary Tier Execution (Prefix-Aware Bounded-Load Replica)
        final_tier = decision.selected_tier
        result, replica_id, kv_hit = await self._invoke_tier(
            tier=final_tier,
            messages=req.messages,
            prefix_hash=prefix_hash,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
        )
        total_cost = estimate_cost_usd(
            self.tiers[final_tier], result.prompt_tokens, result.completion_tokens
        )
        cumulative_ttft = result.ttft_ms
        cumulative_latency = result.total_latency_ms

        # 3. Confidence-Based Cascading Escalation
        cascade_enabled = (
            req.enable_cascade if req.enable_cascade is not None else self.settings.enable_cascade
        )
        escalated = False
        escalation_reason: str | None = None

        if cascade_enabled and final_tier != ModelTier.LARGE:
            verdict = evaluate_response_confidence(
                messages=req.messages,
                response_text=result.content,
                current_tier=final_tier,
                threshold=self.settings.cascade_confidence_threshold,
                model_logprob_confidence=result.logprob_confidence,
            )
            if verdict.should_escalate and verdict.next_tier is not None:
                from_tier = final_tier
                final_tier = verdict.next_tier
                escalated = True
                escalation_reason = verdict.reason
                self.metrics.escalations_total.labels(
                    from_tier=from_tier.value,
                    to_tier=final_tier.value,
                ).inc()

                esc_result, replica_id, kv_hit = await self._invoke_tier(
                    tier=final_tier,
                    messages=req.messages,
                    prefix_hash=prefix_hash,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                )
                total_cost += estimate_cost_usd(
                    self.tiers[final_tier], esc_result.prompt_tokens, esc_result.completion_tokens
                )
                cumulative_ttft += esc_result.ttft_ms
                cumulative_latency += esc_result.total_latency_ms
                result = esc_result

        # 4. Store in Semantic Cache & Update Online Bandit
        if self.settings.enable_semantic_cache and not req.bypass_cache:
            self.semantic_cache.store(
                messages=req.messages,
                response_text=result.content,
                model_id=result.model_id,
                tier=final_tier.value,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
            )

        # Online LinUCB feedback update using cascade outcome as quality signal
        bandit = self.routers[RouterPolicyType.LINUCB_BANDIT.value]
        tier_cost_norm = {ModelTier.SMALL: 0.06, ModelTier.MEDIUM: 0.25, ModelTier.LARGE: 1.0}
        quality_signal = 0.2 if escalated else 0.95
        bandit.update_feedback(
            req.messages,
            decision.selected_tier,
            reward=quality_signal - 0.22 * tier_cost_norm[decision.selected_tier],
        )

        # 5. Emit Prometheus & Rolling Telemetry
        baseline_cost = estimate_cost_usd(
            self.tiers[ModelTier.LARGE], result.prompt_tokens, result.completion_tokens
        )
        cost_saved = max(0.0, baseline_cost - total_cost)

        self.metrics.requests_total.labels(
            policy=decision.policy_used,
            selected_tier=decision.selected_tier.value,
            final_tier=final_tier.value,
            status="ok",
        ).inc()
        self.metrics.ttft_seconds.labels(
            tier=final_tier.value,
            kv_cache_hit=str(kv_hit).lower(),
        ).observe(cumulative_ttft / 1000.0)
        self.metrics.e2e_latency_seconds.labels(tier=final_tier.value).observe(
            cumulative_latency / 1000.0
        )
        self.metrics.cost_usd_total.labels(tier=final_tier.value).inc(total_cost)
        if cost_saved > 0:
            self.metrics.cost_saved_usd_total.inc(cost_saved)

        self.rolling_stats.record(
            policy=decision.policy_used,
            selected_tier=decision.selected_tier.value,
            final_tier=final_tier.value,
            model_id=result.model_id,
            replica_id=replica_id,
            ttft_ms=cumulative_ttft,
            e2e_ms=cumulative_latency,
            cost_usd=total_cost,
            baseline_cost_usd=baseline_cost,
            semantic_hit=False,
            kv_hit=kv_hit,
            escalated=escalated,
            p_small=decision.p_small_succeeds,
        )

        return ChatCompletionResponse(
            model=result.model_id,
            choices=[Choice(message=ChatMessage(role="assistant", content=result.content))],
            usage=UsageInfo(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.prompt_tokens + result.completion_tokens,
            ),
            routing=RoutingMetadata(
                policy_used=decision.policy_used,
                selected_tier=decision.selected_tier,
                final_tier=final_tier,
                model_id=result.model_id,
                replica_id=replica_id,
                prefix_hash=prefix_hash,
                kv_cache_hit=kv_hit,
                semantic_cache_hit=False,
                semantic_similarity=0.0,
                p_small_succeeds=decision.p_small_succeeds,
                p_medium_succeeds=decision.p_medium_succeeds,
                complexity_score=decision.complexity_score,
                escalated=escalated,
                escalation_reason=escalation_reason,
                ttft_ms=round(cumulative_ttft, 2),
                total_latency_ms=round(cumulative_latency, 2),
                estimated_cost_usd=round(total_cost, 7),
                baseline_large_cost_usd=round(baseline_cost, 7),
                cost_saved_usd=round(cost_saved, 7),
                decision_latency_ms=round(decision.decision_latency_ms, 3),
            ),
        )

    async def stream_sse(self, req: ChatCompletionRequest) -> AsyncIterator[str]:
        """OpenAI-compatible Server-Sent Events stream with StrataRoute routing metadata."""
        if not self.rate_limiter.allow(req.client_id):
            raise RateLimitExceededError(f"Rate limit exceeded for client '{req.client_id}'.")

        prefix_hash = compute_prefix_hash(req.messages)
        decision = self._resolve_initial_decision(
            messages=req.messages,
            model_param=req.model,
            quality_threshold=req.quality_threshold,
            router_policy=req.router_policy,
        )
        tier = decision.selected_tier
        spec = self.tiers[tier]
        ring = self.hash_rings[tier]
        selection = ring.acquire(prefix_hash)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        # Emit initial routing metadata chunk
        meta_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": spec.model_id,
            "strataroute": {
                "policy": decision.policy_used,
                "tier": tier.value,
                "replica_id": selection.replica_id,
                "kv_cache_hit": selection.kv_cache_hit,
                "p_small_succeeds": decision.p_small_succeeds,
            },
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(meta_chunk)}\n\n"

        try:
            async for delta in self.provider.stream(
                messages=req.messages,
                spec=spec,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                kv_cache_hit=selection.kv_cache_hit,
                active_load=selection.replica_active_load,
            ):
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": spec.model_id,
                    "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
        finally:
            ring.release(selection.replica_id)

        done_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": spec.model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(done_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    def system_stats(self) -> dict[str, Any]:
        return {
            "backend_mode": self.settings.backend_mode.value,
            "provider": self.provider.provider_name,
            "default_policy": self.settings.router_policy.value,
            "quality_threshold": self.settings.quality_threshold,
            "telemetry": self.rolling_stats.summary(),
            "semantic_cache": self.semantic_cache.stats(),
            "prefix_rings": {t.value: r.stats() for t, r in self.hash_rings.items()},
            "circuit_breakers": {t.value: cb.snapshot() for t, cb in self.circuit_breakers.items()},
        }
