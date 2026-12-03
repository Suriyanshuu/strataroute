"""Unit tests for the learned query-complexity router, calibration, and LinUCB bandit."""

from __future__ import annotations

from pathlib import Path

from strataroute.config import ModelTier, Settings
from strataroute.ml.dataset import generate_benchmark_dataset
from strataroute.ml.router import (
    CalibratedMLRouter,
    HeuristicLengthRouter,
    LinUCBBanditRouter,
)
from strataroute.ml.train import evaluate_policy
from strataroute.schemas import ChatMessage


def test_calibrated_ml_router_outperforms_heuristic_and_persists(tmp_path: Path):
    examples = generate_benchmark_dataset(n_samples=1000, seed=42)
    train_set, val_set = examples[:750], examples[750:]

    ml_router = CalibratedMLRouter()
    metrics = ml_router.fit(train_set, val_set)

    assert metrics["small_head_roc_auc"] >= 0.85
    assert metrics["medium_head_roc_auc"] >= 0.85
    assert metrics["small_head_ece"] <= 0.12

    settings = Settings()
    ml_eval = evaluate_policy(ml_router, val_set, settings, quality_threshold=0.72)
    heur_eval = evaluate_policy(HeuristicLengthRouter(), val_set, settings, quality_threshold=0.72)

    assert ml_eval["accuracy"] > heur_eval["accuracy"] + 0.10
    assert ml_eval["cost_savings_pct"] > 35.0

    # Save & reload roundtrip
    artifact = tmp_path / "router.joblib"
    ml_router.save(artifact)
    loaded = CalibratedMLRouter.load(artifact)

    easy_msg = [ChatMessage(role="user", content="What is the capital of Japan? Keep it short.")]
    hard_msg = [
        ChatMessage(
            role="user",
            content="Prove that there are infinitely many primes congruent to 3 mod 4 rigorously.",
        )
    ]

    d_easy = loaded.route(easy_msg, quality_threshold=0.72)
    d_hard = loaded.route(hard_msg, quality_threshold=0.72)

    assert d_easy.selected_tier == ModelTier.SMALL
    assert d_hard.selected_tier in {ModelTier.MEDIUM, ModelTier.LARGE}
    assert d_easy.p_small_succeeds > d_hard.p_small_succeeds


def test_linucb_bandit_online_update():
    examples = generate_benchmark_dataset(n_samples=300, seed=11)
    bandit = LinUCBBanditRouter(alpha=0.25, cost_lambda=0.20)
    bandit.warm_start(examples[:200])

    msg = [ChatMessage(role="user", content="Summarize this short memo into 3 bullet points.")]
    before_pulls = sum(bandit.arm_pulls.values())
    decision = bandit.route(msg)
    assert decision.selected_tier in {ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE}

    bandit.update_feedback(msg, decision.selected_tier, reward=0.85)
    assert sum(bandit.arm_pulls.values()) == before_pulls + 1


def test_router_architecture_ablation_and_grading_helpers():
    from strataroute.ml.ablation import run_router_architecture_ablation

    examples = generate_benchmark_dataset(n_samples=400, seed=7)
    rows = run_router_architecture_ablation(
        train_set=examples[:300],
        val_set=examples[300:],
        settings=Settings(),
        baseline_large_accuracy=0.98,
    )
    assert len(rows) == 4
    by_name = {r["architecture"]: r for r in rows}
    ml_row = by_name["StrataRoute Calibrated ML (TF-IDF+Struct)"]
    heur_row = by_name["Heuristic Length (Baseline)"]
    assert ml_row["small_roc_auc"] > heur_row["small_roc_auc"] + 0.25
