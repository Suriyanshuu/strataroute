"""CLI to train, calibrate, evaluate, and save StrataRoute's learned router artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from strataroute.config import ModelTier, Settings, estimate_cost_usd
from strataroute.ml.dataset import RoutingExample, generate_benchmark_dataset, load_jsonl_dataset
from strataroute.ml.features import estimate_token_count
from strataroute.ml.router import (
    AlwaysLargeRouter,
    AlwaysSmallRouter,
    BaseRouter,
    CalibratedMLRouter,
    HeuristicLengthRouter,
    LinUCBBanditRouter,
)

console = Console()


def evaluate_policy(
    router: BaseRouter,
    examples: list[RoutingExample],
    settings: Settings,
    quality_threshold: float = 0.72,
    medium_threshold: float = 0.45,
) -> dict[str, float]:
    tiers = settings.build_tier_registry()
    correct = 0
    total_cost = 0.0
    baseline_cost = 0.0
    total_latency_ms = 0.0
    tier_counts = {ModelTier.SMALL: 0, ModelTier.MEDIUM: 0, ModelTier.LARGE: 0}

    for ex in examples:
        msgs = ex.to_messages()
        decision = router.route(
            msgs,
            quality_threshold=quality_threshold,
            medium_threshold=medium_threshold,
        )
        tier = decision.selected_tier
        tier_counts[tier] += 1

        prompt_toks = estimate_token_count(ex.prompt + " " + ex.system_prompt)
        out_toks = ex.est_output_tokens

        spec = tiers[tier]
        total_cost += estimate_cost_usd(spec, prompt_toks, out_toks)
        baseline_cost += estimate_cost_usd(tiers[ModelTier.LARGE], prompt_toks, out_toks)
        total_latency_ms += decision.decision_latency_ms

        if tier == ModelTier.SMALL:
            correct += ex.small_correct
        elif tier == ModelTier.MEDIUM:
            correct += ex.medium_correct
        else:
            correct += ex.large_correct

    n = max(1, len(examples))
    cost_savings_pct = (1.0 - (total_cost / max(1e-12, baseline_cost))) * 100.0
    return {
        "accuracy": round(correct / n, 4),
        "total_cost_usd": round(total_cost, 6),
        "baseline_large_cost_usd": round(baseline_cost, 6),
        "cost_savings_pct": round(cost_savings_pct, 2),
        "avg_decision_latency_ms": round(total_latency_ms / n, 3),
        "pct_small": round(100.0 * tier_counts[ModelTier.SMALL] / n, 1),
        "pct_medium": round(100.0 * tier_counts[ModelTier.MEDIUM] / n, 1),
        "pct_large": round(100.0 * tier_counts[ModelTier.LARGE] / n, 1),
    }


def train_and_save(
    artifact_dir: Path = Path("artifacts"),
    dataset_path: Path | None = None,
    n_samples: int = 2000,
    seed: int = 42,
) -> dict:
    settings = Settings(artifact_dir=artifact_dir)
    if dataset_path is not None and dataset_path.exists():
        examples = load_jsonl_dataset(dataset_path)
    else:
        examples = generate_benchmark_dataset(n_samples=n_samples, seed=seed)

    split = int(len(examples) * 0.75)
    train_set = examples[:split]
    val_set = examples[split:]

    ml_router = CalibratedMLRouter()
    cal_metrics = ml_router.fit(train_set, val_set)

    bandit_router = LinUCBBanditRouter(alpha=0.25, cost_lambda=0.22)
    bandit_router.warm_start(train_set)

    policies: list[tuple[str, BaseRouter]] = [
        ("Always-Large (Baseline)", AlwaysLargeRouter()),
        ("Always-Small (Floor)", AlwaysSmallRouter()),
        ("Heuristic Length Router", HeuristicLengthRouter()),
        ("Calibrated ML Router", ml_router),
        ("LinUCB Contextual Bandit", bandit_router),
    ]

    comparison: dict[str, dict[str, float]] = {}
    for label, policy in policies:
        comparison[label] = evaluate_policy(
            policy,
            val_set,
            settings,
            quality_threshold=settings.quality_threshold,
            medium_threshold=settings.medium_threshold,
        )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    ml_router.save(artifact_dir / "router_model.joblib")

    report = {
        "n_train": len(train_set),
        "n_val": len(val_set),
        "calibration_metrics": cal_metrics,
        "policy_comparison": comparison,
    }
    (artifact_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and calibrate StrataRoute's ML router.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional path to a real JSONL evaluation trace (e.g., artifacts/real_llm_eval_trace.jsonl).",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory to write router_model.joblib and training_report.json.",
    )
    parser.add_argument("--samples", type=int, default=2000, help="Synthetic sample count if no --dataset is given.")
    args = parser.parse_args()

    report = train_and_save(
        artifact_dir=args.artifact_dir,
        dataset_path=args.dataset,
        n_samples=args.samples,
    )
    console.print("[bold green]StrataRoute Router Training Complete[/bold green]")
    console.print(f"Calibration metrics: {report['calibration_metrics']}")

    table = Table(title="Validation Policy Comparison (Holdout Set)")
    table.add_column("Policy", style="cyan")
    table.add_column("Accuracy", justify="right")
    table.add_column("Cost Savings %", justify="right", style="green")
    table.add_column("Small / Med / Large %", justify="right")
    table.add_column("Router Latency (ms)", justify="right")

    for name, m in report["policy_comparison"].items():
        table.add_row(
            name,
            f"{m['accuracy'] * 100:.2f}%",
            f"{m['cost_savings_pct']:.1f}%",
            f"{m['pct_small']:.0f} / {m['pct_medium']:.0f} / {m['pct_large']:.0f}",
            f"{m['avg_decision_latency_ms']:.2f}",
        )
    console.print(table)


if __name__ == "__main__":
    main()
