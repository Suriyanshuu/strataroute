"""Reproducible MLSys Benchmark Suite for StrataRoute.

Runs three quantitative experiments and generates publication-quality plots + JSON telemetry:
  1. Cost vs. Accuracy Pareto Frontier (Calibrated ML Router vs. Heuristic vs. LinUCB vs. Baselines)
  2. Prefix-Aware Bounded-Load Consistent Hashing vs. Unbounded Hashing vs. Round-Robin (KV-Cache & p95 TTFT)
  3. End-to-End Bursty Traffic Gateway Evaluation (Full StrataRoute vs. Always-Large Baseline)
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from strataroute.cache.prefix_router import PrefixAwareHashRing, RoundRobinBalancer
from strataroute.config import RouterPolicyType, Settings
from strataroute.gateway.orchestrator import GatewayOrchestrator
from strataroute.ml.ablation import run_router_architecture_ablation
from strataroute.ml.dataset import generate_benchmark_dataset
from strataroute.ml.router import (
    AlwaysLargeRouter,
    AlwaysSmallRouter,
    CalibratedMLRouter,
    HeuristicLengthRouter,
    LinUCBBanditRouter,
)
from strataroute.ml.train import evaluate_policy
from strataroute.schemas import ChatCompletionRequest, ChatMessage

RESULTS_DIR = Path("benchmarks/results")


def _style_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fafafa",
            "axes.edgecolor": "#cccccc",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
        }
    )


def run_pareto_experiment(settings: Settings) -> dict[str, Any]:
    """Experiment 1: Cost-vs-Accuracy Pareto frontier across routing thresholds."""
    examples = generate_benchmark_dataset(n_samples=2200, seed=42)
    split = 1600
    train_set, val_set = examples[:split], examples[split:]

    ml_router = CalibratedMLRouter()
    cal_metrics = ml_router.fit(train_set, val_set)

    heuristic = HeuristicLengthRouter()
    always_large = AlwaysLargeRouter()
    always_small = AlwaysSmallRouter()

    bandit = LinUCBBanditRouter(alpha=0.20, cost_lambda=0.22)
    bandit.warm_start(train_set)

    large_eval = evaluate_policy(always_large, val_set, settings)
    small_eval = evaluate_policy(always_small, val_set, settings)
    bandit_eval = evaluate_policy(bandit, val_set, settings)

    thresholds = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.72, 0.80, 0.88, 0.94, 0.98]
    ml_curve: list[dict[str, float]] = []
    heur_curve: list[dict[str, float]] = []

    for th in thresholds:
        med_th = max(0.10, round(th - 0.27, 2))
        m_res = evaluate_policy(ml_router, val_set, settings, quality_threshold=th, medium_threshold=med_th)
        m_res["threshold"] = th
        m_res["relative_cost_pct"] = round(100.0 - m_res["cost_savings_pct"], 2)
        ml_curve.append(m_res)

        h_res = evaluate_policy(heuristic, val_set, settings, quality_threshold=th, medium_threshold=med_th)
        h_res["threshold"] = th
        h_res["relative_cost_pct"] = round(100.0 - h_res["cost_savings_pct"], 2)
        heur_curve.append(h_res)

    # Plot Pareto Frontier
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=160)
    ax.plot(
        [p["relative_cost_pct"] for p in ml_curve],
        [p["accuracy"] * 100 for p in ml_curve],
        marker="o",
        linewidth=2.4,
        color="#2563eb",
        label="StrataRoute Calibrated ML Router",
    )
    ax.plot(
        [p["relative_cost_pct"] for p in heur_curve],
        [p["accuracy"] * 100 for p in heur_curve],
        marker="s",
        linestyle="--",
        linewidth=2.0,
        color="#ea580c",
        label="Heuristic Length Router (Baseline)",
    )
    ax.scatter(
        [100.0 - bandit_eval["cost_savings_pct"]],
        [bandit_eval["accuracy"] * 100],
        s=130,
        marker="*",
        color="#16a34a",
        zorder=5,
        label="LinUCB Contextual Bandit",
    )
    ax.scatter(
        [100.0],
        [large_eval["accuracy"] * 100],
        s=90,
        marker="D",
        color="#111827",
        zorder=5,
        label="Always-Large (Quality Ceiling)",
    )
    ax.scatter(
        [100.0 - small_eval["cost_savings_pct"]],
        [small_eval["accuracy"] * 100],
        s=90,
        marker="^",
        color="#6b7280",
        zorder=5,
        label="Always-Small (Cost Floor)",
    )

    ax.axhline(
        large_eval["accuracy"] * 95.0,
        color="#9ca3af",
        linestyle=":",
        linewidth=1.3,
        label="95% of Always-Large Quality Target",
    )

    ax.set_xlabel("Relative Inference Cost (% of Always-Large Baseline)")
    ax.set_ylabel("Holdout Task Accuracy (%)")
    ax.set_title("StrataRoute: Cost vs. Accuracy Pareto Frontier (n=600 Holdout)")
    ax.set_xlim(0, 105)
    ax.set_ylim(50, 102)
    ax.legend(loc="lower right", frameon=True, fontsize=9.2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "pareto_frontier.png")
    plt.close(fig)

    # Compute cost savings at >= 95% of Always-Large accuracy
    target_acc = large_eval["accuracy"] * 0.95
    ml_95 = [p for p in ml_curve if p["accuracy"] >= target_acc]
    heur_95 = [p for p in heur_curve if p["accuracy"] >= target_acc]
    best_ml_savings_95 = max((p["cost_savings_pct"] for p in ml_95), default=0.0)
    best_heur_savings_95 = max((p["cost_savings_pct"] for p in heur_95), default=0.0)

    return {
        "calibration": cal_metrics,
        "always_large": large_eval,
        "always_small": small_eval,
        "linucb_bandit": bandit_eval,
        "cost_savings_at_95pct_quality": {
            "calibrated_ml_pct": best_ml_savings_95,
            "heuristic_pct": best_heur_savings_95,
        },
        "ml_pareto_curve": ml_curve,
        "heuristic_pareto_curve": heur_curve,
        "architecture_ablation": run_router_architecture_ablation(
            train_set=train_set,
            val_set=val_set,
            settings=settings,
            baseline_large_accuracy=large_eval["accuracy"],
        ),
    }


def plot_architecture_ablation(rows: list[dict[str, Any]]) -> None:
    """Plot ROC-AUC, Cost Savings @95% Quality, and Routing Latency across 4 ML architectures."""
    labels = [
        r["architecture"]
        .replace(" (Baseline)", "")
        .replace(" (TF-IDF+Struct)", "")
        .replace("StrataRoute ", "")
        for r in rows
    ]
    aucs = [r["small_roc_auc"] for r in rows]
    savings = [r["savings_at_95pct_quality"] for r in rows]
    latencies = [r["p95_latency_ms"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4), dpi=160)
    colors = ["#94a3b8", "#f59e0b", "#8b5cf6", "#2563eb"]

    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, [a * 100 for a in aucs], width=w, color="#2563eb", label="Small-Head ROC-AUC (%)")
    ax1.bar(x + w / 2, savings, width=w, color="#0d9488", label="Cost Savings @95% Quality (%)")
    ax1.set_title("Discrimination Quality vs. Cost Savings")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 108)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=16, ha="right")
    ax1.legend(loc="upper left", fontsize=8.8)

    bars = ax2.bar(labels, latencies, color=colors, width=0.52)
    ax2.set_title("p95 Router Inference Latency (ms, lower is better)")
    ax2.set_ylabel("Latency (ms)")
    ax2.tick_params(axis="x", rotation=16)
    for bar, v in zip(bars, latencies, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}ms", ha="center", fontweight="bold", fontsize=9)

    fig.suptitle("Router Architecture Ablation: Quality, Calibration & Latency Tradeoffs", fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "router_architecture_ablation.png")
    plt.close(fig)


def run_kv_cache_ablation(n_requests: int = 1200, seed: int = 99) -> dict[str, Any]:
    """Experiment 2: Bounded-Load Prefix Hashing vs. Unbounded Hashing vs. Round-Robin.

    Models skewed multi-tenant traffic (Zipfian system prompt popularity with bursts) across
    4 GPU replicas with limited KV-cache capacity (12 prefix slots per replica) and queueing delay.
    """
    rng = random.Random(seed)
    replicas = [f"gpu-replica-{i}" for i in range(4)]

    # Zipfian weights over 32 tenant system prompts (top 3 prompts get heavy bursty traffic)
    prompts = [f"tenant-sys-prefix-{i:02d}" for i in range(32)]
    weights = [1.0 / ((i + 1) ** 1.25) for i in range(len(prompts))]
    trace = rng.choices(prompts, weights=weights, k=n_requests)

    # Simulate bursty overlapping windows of 16 concurrent in-flight requests
    window_size = 16
    base_ttft = 180.0
    kv_speedup = 0.34
    max_slots = 4

    def simulate_balancer(mode: str) -> dict[str, float]:
        if mode == "round_robin":
            bal: Any = RoundRobinBalancer(replicas, kv_cache_capacity_per_replica=10)
        elif mode == "unbounded_prefix":
            bal = PrefixAwareHashRing(replicas, load_factor=50.0, kv_cache_capacity_per_replica=10)
        else:
            bal = PrefixAwareHashRing(replicas, load_factor=1.25, kv_cache_capacity_per_replica=10)

        ttfts: list[float] = []
        kv_hits = 0
        max_imbalances: list[float] = []

        for start in range(0, len(trace), window_size):
            batch = trace[start : start + window_size]
            selections = [bal.acquire(p) for p in batch]

            # Record load imbalance ratio during burst peak
            loads = list(bal._active_load.values())
            avg_l = sum(loads) / len(loads)
            max_imbalances.append(max(loads) / max(1e-6, avg_l))

            for sel in selections:
                if sel.kv_cache_hit:
                    kv_hits += 1
                ttft = base_ttft * (kv_speedup if sel.kv_cache_hit else 1.0)
                # Queueing penalty when a replica exceeds its concurrent batch slots
                util = sel.replica_active_load / max_slots
                if util > 1.0:
                    ttft += base_ttft * ((util - 0.85) ** 2.1) * 1.9
                ttfts.append(ttft)

            for sel in selections:
                bal.release(sel.replica_id)

        return {
            "kv_hit_rate_pct": round(100.0 * kv_hits / n_requests, 2),
            "p50_ttft_ms": round(float(np.percentile(ttfts, 50)), 2),
            "p95_ttft_ms": round(float(np.percentile(ttfts, 95)), 2),
            "p99_ttft_ms": round(float(np.percentile(ttfts, 99)), 2),
            "avg_peak_imbalance_ratio": round(float(np.mean(max_imbalances)), 2),
        }

    results = {
        "Round-Robin": simulate_balancer("round_robin"),
        "Unbounded Prefix Hash": simulate_balancer("unbounded_prefix"),
        "StrataRoute Bounded-Load (1.25x)": simulate_balancer("bounded_prefix"),
    }

    # Plot dual-panel ablation chart
    labels = list(results.keys())
    kv_rates = [results[k]["kv_hit_rate_pct"] for k in labels]
    p50s = [results[k]["p50_ttft_ms"] for k in labels]
    p95s = [results[k]["p95_ttft_ms"] for k in labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5), dpi=160)
    colors = ["#94a3b8", "#f59e0b", "#2563eb"]

    bars = ax1.bar(labels, kv_rates, color=colors, width=0.55)
    ax1.set_title("KV-Cache Prefix Hit Rate (%)")
    ax1.set_ylabel("Hit Rate (%)")
    ax1.set_ylim(0, 105)
    ax1.tick_params(axis="x", rotation=14)
    for bar, val in zip(bars, kv_rates, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val:.1f}%", ha="center", fontweight="bold")

    x = np.arange(len(labels))
    w = 0.34
    ax2.bar(x - w / 2, p50s, width=w, color="#3b82f6", label="p50 TTFT (ms)")
    ax2.bar(x + w / 2, p95s, width=w, color="#ef4444", label="p95 TTFT (ms)")
    ax2.set_title("Tail TTFT Under Skewed Burst Load")
    ax2.set_ylabel("Latency (ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=14)
    ax2.legend()

    fig.suptitle("Prefix-Aware Bounded-Load Consistent Hashing Ablation (n=1,200 Requests)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "kv_cache_ablation.png")
    plt.close(fig)

    return results


async def run_end_to_end_burst_benchmark(n_requests: int = 240, concurrency: int = 16) -> dict[str, Any]:
    """Experiment 3: Full async gateway burst load test comparing StrataRoute vs Always-Large."""
    rng = random.Random(2026)
    dataset = generate_benchmark_dataset(n_samples=200, seed=77)

    # Create burst workload with 25% near-duplicate queries (to exercise semantic cache)
    workload: list[ChatCompletionRequest] = []
    seen_prompts: list[list[ChatMessage]] = []
    for i in range(n_requests):
        if seen_prompts and rng.random() < 0.25:
            base_msgs = rng.choice(seen_prompts)
            # Slight paraphrase / whitespace variation for semantic match
            msgs = [
                ChatMessage(role=m.role, content=(m.content + " ") if m.role == "user" else m.content)
                for m in base_msgs
            ]
        else:
            ex = dataset[i % len(dataset)]
            msgs = ex.to_messages()
            seen_prompts.append(msgs)

        workload.append(
            ChatCompletionRequest(
                model="auto",
                messages=msgs,
                max_tokens=160,
                client_id=f"bench-tenant-{i % 6}",
            )
        )

    async def execute_stack(enable_strataroute: bool) -> dict[str, Any]:
        settings = Settings(
            router_policy=(
                RouterPolicyType.CALIBRATED_ML
                if enable_strataroute
                else RouterPolicyType.ALWAYS_LARGE
            ),
            enable_semantic_cache=enable_strataroute,
            enable_cascade=enable_strataroute,
            rate_limit_rps=5000.0,
            rate_limit_burst=5000,
        )
        orch = GatewayOrchestrator(settings=settings, sleep_scale=0.002)
        sem = asyncio.Semaphore(concurrency)

        async def _send(req: ChatCompletionRequest):
            async with sem:
                return await orch.complete(req)

        await asyncio.gather(*(_send(r) for r in workload))
        return orch.rolling_stats.summary()

    baseline_summary = await execute_stack(enable_strataroute=False)
    strataroute_summary = await execute_stack(enable_strataroute=True)

    # Plot latency & cost comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4), dpi=160)
    metrics_labels = ["p50 TTFT", "p95 TTFT", "p99 TTFT"]
    base_vals = [
        baseline_summary["ttft_p50_ms"],
        baseline_summary["ttft_p95_ms"],
        baseline_summary["ttft_p99_ms"],
    ]
    sr_vals = [
        strataroute_summary["ttft_p50_ms"],
        strataroute_summary["ttft_p95_ms"],
        strataroute_summary["ttft_p99_ms"],
    ]

    x = np.arange(len(metrics_labels))
    w = 0.35
    ax1.bar(x - w / 2, base_vals, width=w, color="#64748b", label="Always-Large Baseline")
    ax1.bar(x + w / 2, sr_vals, width=w, color="#2563eb", label="StrataRoute Full Stack")
    ax1.set_title("TTFT Latency Under Concurrent Burst (ms)")
    ax1.set_ylabel("Latency (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_labels)
    ax1.legend()

    cost_labels = ["Always-Large", "StrataRoute"]
    cost_vals = [
        baseline_summary["total_cost_usd"] * 1000.0,
        strataroute_summary["total_cost_usd"] * 1000.0,
    ]
    bars = ax2.bar(cost_labels, cost_vals, color=["#64748b", "#16a34a"], width=0.48)
    ax2.set_title("Total Burst Cost (millidollars per 240 reqs)")
    ax2.set_ylabel("Cost (m$ USD)")
    for bar, v in zip(bars, cost_vals, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"${v:.2f}m", ha="center", fontweight="bold")

    fig.suptitle(
        f"End-to-End Gateway Load Test (n={n_requests}, concurrency={concurrency})",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "burst_latency_breakdown.png")
    plt.close(fig)

    return {
        "n_requests": n_requests,
        "concurrency": concurrency,
        "always_large_baseline": {k: v for k, v in baseline_summary.items() if k != "recent_events"},
        "strataroute_full_stack": {
            k: v for k, v in strataroute_summary.items() if k != "recent_events"
        },
    }


def main() -> None:
    _style_matplotlib()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    settings = Settings()

    print("[1/4] Running Cost vs. Accuracy Pareto Frontier & 4-Architecture Ablation...")
    pareto = run_pareto_experiment(settings)
    plot_architecture_ablation(pareto["architecture_ablation"])

    print("[2/4] Running Prefix-Aware Bounded-Load KV-Cache ablation...")
    kv_ablation = run_kv_cache_ablation()

    print("[3/4] Running End-to-End Bursty Gateway Load Test...")
    burst = asyncio.run(run_end_to_end_burst_benchmark())

    print("[4/4] Writing summary report...")
    summary = {
        "pareto_experiment": pareto,
        "kv_cache_ablation": kv_ablation,
        "burst_load_test": burst,
    }
    out_path = RESULTS_DIR / "benchmark_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== StrataRoute Benchmark Highlights ===")
    print(
        f"Pareto Cost Savings @ >=95% of Always-Large Quality: "
        f"Calibrated ML = {pareto['cost_savings_at_95pct_quality']['calibrated_ml_pct']}% "
        f"vs Heuristic = {pareto['cost_savings_at_95pct_quality']['heuristic_pct']}%"
    )
    print(f"Architecture Ablation: {json.dumps(pareto['architecture_ablation'], indent=2)}")
    print(f"KV-Cache Ablation: {json.dumps(kv_ablation, indent=2)}")
    sr = burst["strataroute_full_stack"]
    bl = burst["always_large_baseline"]
    print(
        f"Burst Load Test: p95 TTFT {bl['ttft_p95_ms']}ms -> {sr['ttft_p95_ms']}ms | "
        f"Cost Savings = {sr['cost_savings_pct']}% | "
        f"Semantic Cache Hit Rate = {sr['semantic_cache_hit_rate'] * 100:.1f}%"
    )
    print(f"Saved JSON + 4 charts to {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
