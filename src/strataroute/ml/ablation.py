"""Multi-architecture router ablation study (Linear vs. GBDT vs. SVD+Neural MLP).

Compares four distinct routing model families on the same holdout split across:
  - Small/Medium ROC-AUC, Brier score, and Expected Calibration Error (ECE)
  - Cost savings while preserving >= 95% of Always-Large accuracy
  - p50 & p95 per-request routing overhead (ms)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from strataroute.config import ModelTier, Settings, estimate_cost_usd
from strataroute.ml.dataset import RoutingExample
from strataroute.ml.features import estimate_token_count, extract_features_and_text
from strataroute.ml.router import (
    BaseRouter,
    CalibratedMLRouter,
    HeuristicLengthRouter,
    RoutingDecision,
    expected_calibration_error,
)
from strataroute.schemas import ChatMessage


class StructuralGBDTRouter(BaseRouter):
    """Tabular-only HistGradientBoosting router using only the 20 structural features."""

    policy_name = "structural_gbdt"

    def __init__(self) -> None:
        self.small_clf: CalibratedClassifierCV | None = None
        self.medium_clf: CalibratedClassifierCV | None = None
        self.is_fitted = False

    def _dense_matrix(self, examples: list[RoutingExample]) -> np.ndarray:
        return np.vstack([extract_features_and_text(ex.to_messages())[1] for ex in examples])

    def fit(self, train_examples: list[RoutingExample]) -> None:
        x_train = self._dense_matrix(train_examples)
        y_small = np.array([ex.small_correct for ex in train_examples], dtype=int)
        y_med = np.array([ex.medium_correct for ex in train_examples], dtype=int)

        self.small_clf = CalibratedClassifierCV(
            HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, max_iter=120, random_state=42),
            method="sigmoid",
            cv=5,
        )
        self.medium_clf = CalibratedClassifierCV(
            HistGradientBoostingClassifier(max_depth=5, learning_rate=0.06, max_iter=120, random_state=42),
            method="sigmoid",
            cv=5,
        )
        self.small_clf.fit(x_train, y_small)
        self.medium_clf.fit(x_train, y_med)
        self.is_fitted = True

    def evaluate(self, examples: list[RoutingExample]) -> dict[str, float]:
        assert self.is_fitted and self.small_clf and self.medium_clf
        x_val = self._dense_matrix(examples)
        y_small = np.array([ex.small_correct for ex in examples], dtype=int)
        y_med = np.array([ex.medium_correct for ex in examples], dtype=int)
        p_s = self.small_clf.predict_proba(x_val)[:, 1]
        p_m = self.medium_clf.predict_proba(x_val)[:, 1]
        return {
            "small_head_roc_auc": round(float(roc_auc_score(y_small, p_s)), 4),
            "small_head_brier": round(float(brier_score_loss(y_small, p_s)), 4),
            "small_head_ece": round(expected_calibration_error(y_small, p_s), 4),
            "medium_head_roc_auc": round(float(roc_auc_score(y_med, p_m)), 4),
            "medium_head_ece": round(expected_calibration_error(y_med, p_m), 4),
        }

    def route(
        self,
        messages: list[ChatMessage],
        quality_threshold: float = 0.72,
        medium_threshold: float = 0.45,
    ) -> RoutingDecision:
        assert self.is_fitted and self.small_clf and self.medium_clf
        t0 = time.perf_counter()
        _, vec, feat = extract_features_and_text(messages)
        x = vec.reshape(1, -1)
        p_s = float(self.small_clf.predict_proba(x)[0, 1])
        p_m = max(p_s, float(self.medium_clf.predict_proba(x)[0, 1]))
        tier = (
            ModelTier.SMALL
            if p_s >= quality_threshold
            else (ModelTier.MEDIUM if p_m >= medium_threshold else ModelTier.LARGE)
        )
        return RoutingDecision(
            policy_used=self.policy_name,
            selected_tier=tier,
            p_small_succeeds=round(p_s, 4),
            p_medium_succeeds=round(p_m, 4),
            complexity_score=round(max(0.0, min(1.0, 1.0 - (0.65 * p_s + 0.35 * p_m))), 4),
            decision_latency_ms=(time.perf_counter() - t0) * 1000.0,
            features=feat,
        )


class DenseEmbeddingMLPRouter(BaseRouter):
    """Dense latent-semantic SVD(96) + 20 structural features -> 2-layer calibrated Neural MLP."""

    policy_name = "dense_svd_mlp"

    def __init__(self, n_components: int = 96) -> None:
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=2, sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.scaler = StandardScaler()
        self.small_clf: CalibratedClassifierCV | None = None
        self.medium_clf: CalibratedClassifierCV | None = None
        self.is_fitted = False

    def _featurize(self, examples: list[RoutingExample], fit: bool) -> np.ndarray:
        texts, rows = [], []
        for ex in examples:
            txt, vec, _ = extract_features_and_text(ex.to_messages())
            texts.append(txt)
            rows.append(vec)
        x_num = np.vstack(rows)
        if fit:
            x_emb = self.svd.fit_transform(self.tfidf.fit_transform(texts))
            x_scaled = self.scaler.fit_transform(np.hstack([x_emb, x_num]))
        else:
            x_emb = self.svd.transform(self.tfidf.transform(texts))
            x_scaled = self.scaler.transform(np.hstack([x_emb, x_num]))
        return x_scaled

    def fit(self, train_examples: list[RoutingExample]) -> None:
        x_train = self._featurize(train_examples, fit=True)
        y_small = np.array([ex.small_correct for ex in train_examples], dtype=int)
        y_med = np.array([ex.medium_correct for ex in train_examples], dtype=int)

        mlp_small = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-2,
            max_iter=250,
            early_stopping=True,
            random_state=42,
        )
        mlp_med = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-2,
            max_iter=250,
            early_stopping=True,
            random_state=42,
        )
        self.small_clf = CalibratedClassifierCV(mlp_small, method="sigmoid", cv=3)
        self.medium_clf = CalibratedClassifierCV(mlp_med, method="sigmoid", cv=3)
        self.small_clf.fit(x_train, y_small)
        self.medium_clf.fit(x_train, y_med)
        self.is_fitted = True

    def evaluate(self, examples: list[RoutingExample]) -> dict[str, float]:
        assert self.is_fitted and self.small_clf and self.medium_clf
        x_val = self._featurize(examples, fit=False)
        y_small = np.array([ex.small_correct for ex in examples], dtype=int)
        y_med = np.array([ex.medium_correct for ex in examples], dtype=int)
        p_s = self.small_clf.predict_proba(x_val)[:, 1]
        p_m = self.medium_clf.predict_proba(x_val)[:, 1]
        return {
            "small_head_roc_auc": round(float(roc_auc_score(y_small, p_s)), 4),
            "small_head_brier": round(float(brier_score_loss(y_small, p_s)), 4),
            "small_head_ece": round(expected_calibration_error(y_small, p_s), 4),
            "medium_head_roc_auc": round(float(roc_auc_score(y_med, p_m)), 4),
            "medium_head_ece": round(expected_calibration_error(y_med, p_m), 4),
        }

    def route(
        self,
        messages: list[ChatMessage],
        quality_threshold: float = 0.72,
        medium_threshold: float = 0.45,
    ) -> RoutingDecision:
        assert self.is_fitted and self.small_clf and self.medium_clf
        t0 = time.perf_counter()
        txt, vec, feat = extract_features_and_text(messages)
        x_emb = self.svd.transform(self.tfidf.transform([txt]))
        x = self.scaler.transform(np.hstack([x_emb, vec.reshape(1, -1)]))
        p_s = float(self.small_clf.predict_proba(x)[0, 1])
        p_m = max(p_s, float(self.medium_clf.predict_proba(x)[0, 1]))
        tier = (
            ModelTier.SMALL
            if p_s >= quality_threshold
            else (ModelTier.MEDIUM if p_m >= medium_threshold else ModelTier.LARGE)
        )
        return RoutingDecision(
            policy_used=self.policy_name,
            selected_tier=tier,
            p_small_succeeds=round(p_s, 4),
            p_medium_succeeds=round(p_m, 4),
            complexity_score=round(max(0.0, min(1.0, 1.0 - (0.65 * p_s + 0.35 * p_m))), 4),
            decision_latency_ms=(time.perf_counter() - t0) * 1000.0,
            features=feat,
        )


def _sweep_thresholds_from_probs(
    examples: list[RoutingExample],
    p_small: np.ndarray,
    p_medium: np.ndarray,
    settings: Settings,
    quality_threshold: float,
    medium_threshold: float,
) -> tuple[float, float]:
    """Compute (accuracy, cost_savings_pct) directly from precomputed probabilities."""
    tiers = settings.build_tier_registry()
    correct = 0
    total_cost = 0.0
    baseline_cost = 0.0
    for ex, ps, pm in zip(examples, p_small, p_medium, strict=True):
        if ps >= quality_threshold:
            tier = ModelTier.SMALL
            correct += ex.small_correct
        elif pm >= medium_threshold:
            tier = ModelTier.MEDIUM
            correct += ex.medium_correct
        else:
            tier = ModelTier.LARGE
            correct += ex.large_correct
        ptoks = estimate_token_count(ex.prompt + " " + ex.system_prompt)
        total_cost += estimate_cost_usd(tiers[tier], ptoks, ex.est_output_tokens)
        baseline_cost += estimate_cost_usd(tiers[ModelTier.LARGE], ptoks, ex.est_output_tokens)

    acc = correct / max(1, len(examples))
    savings = (1.0 - total_cost / max(1e-12, baseline_cost)) * 100.0
    return acc, savings


def run_router_architecture_ablation(
    train_set: list[RoutingExample],
    val_set: list[RoutingExample],
    settings: Settings,
    baseline_large_accuracy: float,
) -> list[dict[str, Any]]:
    """Train and benchmark 4 router architectures on identical holdout data."""
    linear_ml = CalibratedMLRouter()
    linear_cal = linear_ml.fit(train_set, val_set)

    gbdt = StructuralGBDTRouter()
    gbdt.fit(train_set)
    gbdt_cal = gbdt.evaluate(val_set)

    mlp = DenseEmbeddingMLPRouter(n_components=96)
    mlp.fit(train_set)
    mlp_cal = mlp.evaluate(val_set)

    heuristic = HeuristicLengthRouter()

    # Batch-predict probabilities ONCE per model for fast threshold sweeps
    y_small = np.array([ex.small_correct for ex in val_set], dtype=int)
    heur_decisions = [heuristic.route(ex.to_messages()) for ex in val_set]
    p_heur_s = np.array([d.p_small_succeeds for d in heur_decisions])
    p_heur_m = np.array([d.p_medium_succeeds for d in heur_decisions])
    heur_cal = {
        "small_head_roc_auc": round(float(roc_auc_score(y_small, p_heur_s)), 4),
        "small_head_brier": round(float(brier_score_loss(y_small, p_heur_s)), 4),
        "small_head_ece": round(expected_calibration_error(y_small, p_heur_s), 4),
        "medium_head_roc_auc": round(float(roc_auc_score(y_small, p_heur_m)), 4),
        "medium_head_ece": round(expected_calibration_error(y_small, p_heur_m), 4),
    }

    assert linear_ml.small_clf and linear_ml.medium_clf
    x_lin_val = linear_ml._featurize_batch(val_set, fit=False)
    p_lin_s = linear_ml.small_clf.predict_proba(x_lin_val)[:, 1]
    p_lin_m = np.maximum(p_lin_s, linear_ml.medium_clf.predict_proba(x_lin_val)[:, 1])

    assert gbdt.small_clf and gbdt.medium_clf
    x_gbdt_val = gbdt._dense_matrix(val_set)
    p_gbdt_s = gbdt.small_clf.predict_proba(x_gbdt_val)[:, 1]
    p_gbdt_m = np.maximum(p_gbdt_s, gbdt.medium_clf.predict_proba(x_gbdt_val)[:, 1])

    assert mlp.small_clf and mlp.medium_clf
    x_mlp_val = mlp._featurize(val_set, fit=False)
    p_mlp_s = mlp.small_clf.predict_proba(x_mlp_val)[:, 1]
    p_mlp_m = np.maximum(p_mlp_s, mlp.medium_clf.predict_proba(x_mlp_val)[:, 1])

    candidates: list[tuple[str, BaseRouter, dict[str, Any], np.ndarray, np.ndarray]] = [
        ("Heuristic Length (Baseline)", heuristic, heur_cal, p_heur_s, p_heur_m),
        ("Structural-Only GBDT", gbdt, gbdt_cal, p_gbdt_s, p_gbdt_m),
        ("Dense SVD(96) + Neural MLP", mlp, mlp_cal, p_mlp_s, p_mlp_m),
        ("StrataRoute Calibrated ML (TF-IDF+Struct)", linear_ml, linear_cal, p_lin_s, p_lin_m),
    ]

    thresholds = [0.45, 0.60, 0.72, 0.82, 0.90, 0.94, 0.98]
    target_acc = baseline_large_accuracy * 0.95
    rows: list[dict[str, Any]] = []

    for label, router, cal, ps, pm in candidates:
        # Measure realistic single-request online latency across 60 samples
        latencies = [router.route(ex.to_messages()).decision_latency_ms for ex in val_set[:60]]
        acc_072, sav_072 = _sweep_thresholds_from_probs(val_set, ps, pm, settings, 0.72, 0.45)

        best_savings_95 = 0.0
        for th in thresholds:
            med_th = max(0.10, round(th - 0.27, 2))
            acc, sav = _sweep_thresholds_from_probs(val_set, ps, pm, settings, th, med_th)
            if acc >= target_acc:
                best_savings_95 = max(best_savings_95, sav)

        rows.append(
            {
                "architecture": label,
                "small_roc_auc": cal["small_head_roc_auc"],
                "medium_roc_auc": cal["medium_head_roc_auc"],
                "small_ece": cal["small_head_ece"],
                "accuracy_at_072": round(acc_072 * 100, 2),
                "savings_at_072_pct": round(sav_072, 2),
                "savings_at_95pct_quality": round(best_savings_95, 2),
                "p50_latency_ms": round(float(np.percentile(latencies, 50)), 3),
                "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
            }
        )

    _ = (csr_matrix, hstack)
    return rows
