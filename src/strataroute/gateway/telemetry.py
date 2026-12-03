"""Prometheus metrics and rolling live telemetry aggregator (KEDA-ready)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


class GatewayMetrics:
    """Isolated Prometheus metrics registry for StrataRoute."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.requests_total = Counter(
            "strataroute_requests_total",
            "Total inference requests processed by tier and policy",
            ["policy", "selected_tier", "final_tier", "status"],
            registry=self.registry,
        )
        self.ttft_seconds = Histogram(
            "strataroute_ttft_seconds",
            "Time-to-First-Token (TTFT) latency in seconds",
            ["tier", "kv_cache_hit"],
            buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0, 2.5, 5.0),
            registry=self.registry,
        )
        self.e2e_latency_seconds = Histogram(
            "strataroute_e2e_latency_seconds",
            "End-to-end completion latency in seconds",
            ["tier"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0),
            registry=self.registry,
        )
        self.router_decision_seconds = Histogram(
            "strataroute_router_decision_seconds",
            "ML router decision overhead in seconds",
            ["policy"],
            buckets=(0.0002, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025),
            registry=self.registry,
        )
        self.cost_usd_total = Counter(
            "strataroute_cost_usd_total",
            "Cumulative estimated inference cost in USD",
            ["tier"],
            registry=self.registry,
        )
        self.cost_saved_usd_total = Counter(
            "strataroute_cost_saved_usd_total",
            "Cumulative estimated USD saved relative to Always-Large baseline",
            registry=self.registry,
        )
        self.semantic_cache_events = Counter(
            "strataroute_semantic_cache_events_total",
            "Semantic cache hits and misses",
            ["event"],
            registry=self.registry,
        )
        self.kv_cache_events = Counter(
            "strataroute_kv_cache_events_total",
            "Prefix-aware KV-cache hits and misses",
            ["tier", "event"],
            registry=self.registry,
        )
        self.escalations_total = Counter(
            "strataroute_escalations_total",
            "Confidence-based cascade escalations",
            ["from_tier", "to_tier"],
            registry=self.registry,
        )
        # Primary KEDA autoscaling metric
        self.active_queue_depth = Gauge(
            "strataroute_active_queue_depth",
            "Current in-flight inference requests per tier (KEDA scaling signal)",
            ["tier"],
            registry=self.registry,
        )

    def render_prometheus(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST


@dataclass
class RollingStats:
    """In-memory rolling telemetry window for /v1/stats and the live dashboard."""

    window_size: int = 500
    total_requests: int = 0
    total_cost_usd: float = 0.0
    total_baseline_cost_usd: float = 0.0
    total_escalations: int = 0
    semantic_hits: int = 0
    kv_hits: int = 0
    tier_counts: dict[str, int] = field(
        default_factory=lambda: {"small": 0, "medium": 0, "large": 0}
    )
    ttft_window: deque[float] = field(default_factory=lambda: deque(maxlen=500))
    e2e_window: deque[float] = field(default_factory=lambda: deque(maxlen=500))
    recent_events: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=40))

    def record(
        self,
        *,
        policy: str,
        selected_tier: str,
        final_tier: str,
        model_id: str,
        replica_id: str,
        ttft_ms: float,
        e2e_ms: float,
        cost_usd: float,
        baseline_cost_usd: float,
        semantic_hit: bool,
        kv_hit: bool,
        escalated: bool,
        p_small: float,
    ) -> None:
        self.total_requests += 1
        self.total_cost_usd += cost_usd
        self.total_baseline_cost_usd += baseline_cost_usd
        self.tier_counts[final_tier] = self.tier_counts.get(final_tier, 0) + 1
        if semantic_hit:
            self.semantic_hits += 1
        if kv_hit:
            self.kv_hits += 1
        if escalated:
            self.total_escalations += 1

        self.ttft_window.append(ttft_ms)
        self.e2e_window.append(e2e_ms)
        self.recent_events.appendleft(
            {
                "policy": policy,
                "selected_tier": selected_tier,
                "final_tier": final_tier,
                "model_id": model_id,
                "replica_id": replica_id,
                "ttft_ms": round(ttft_ms, 2),
                "e2e_ms": round(e2e_ms, 2),
                "cost_usd": round(cost_usd, 6),
                "semantic_hit": semantic_hit,
                "kv_hit": kv_hit,
                "escalated": escalated,
                "p_small": round(p_small, 3),
            }
        )

    def summary(self) -> dict[str, Any]:
        ttfts = list(self.ttft_window)
        e2es = list(self.e2e_window)
        n = max(1, self.total_requests)
        saved = max(0.0, self.total_baseline_cost_usd - self.total_cost_usd)
        savings_pct = (
            (saved / self.total_baseline_cost_usd) * 100.0
            if self.total_baseline_cost_usd > 1e-12
            else 0.0
        )
        return {
            "total_requests": self.total_requests,
            "tier_distribution": dict(self.tier_counts),
            "semantic_cache_hit_rate": round(self.semantic_hits / n, 4),
            "kv_cache_hit_rate": round(self.kv_hits / n, 4),
            "escalation_rate": round(self.total_escalations / n, 4),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "baseline_large_cost_usd": round(self.total_baseline_cost_usd, 6),
            "cost_saved_usd": round(saved, 6),
            "cost_savings_pct": round(savings_pct, 2),
            "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2) if ttfts else 0.0,
            "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2) if ttfts else 0.0,
            "ttft_p99_ms": round(float(np.percentile(ttfts, 99)), 2) if ttfts else 0.0,
            "e2e_p50_ms": round(float(np.percentile(e2es, 50)), 2) if e2es else 0.0,
            "e2e_p95_ms": round(float(np.percentile(e2es, 95)), 2) if e2es else 0.0,
            "recent_events": list(self.recent_events),
        }
