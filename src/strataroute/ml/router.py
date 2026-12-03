"""Learned query-complexity routers and contextual bandit policy for StrataRoute.

Implements five comparable routing strategies:
1. AlwaysLargeRouter      - Quality ceiling baseline
2. AlwaysSmallRouter      - Cost floor baseline
3. HeuristicLengthRouter  - Naive token-length + keyword baseline
4. CalibratedMLRouter     - Dual-head TF-IDF + structural features with Platt calibration
5. LinUCBBanditRouter     - Online Disjoint LinUCB contextual bandit using Sherman-Morrison updates
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from strataroute.config import ModelTier, RouterPolicyType
from strataroute.ml.dataset import RoutingExample
from strataroute.ml.features import FEATURE_NAMES, extract_features_and_text
from strataroute.schemas import ChatMessage


@dataclass(frozen=True)
class RoutingDecision:
    policy_used: str
    selected_tier: ModelTier
    p_small_succeeds: float
    p_medium_succeeds: float
    complexity_score: float
    decision_latency_ms: float
    features: dict[str, float]


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


class BaseRouter:
    policy_name: str = "base"

    def route(
        self,
        messages: list[ChatMessage],
        quality_threshold: float = 0.72,
        medium_threshold: float = 0.45,
    ) -> RoutingDecision:
        raise NotImplementedError

    def update_feedback(
        self,
        messages: list[ChatMessage],
        tier: ModelTier,
        reward: float,
    ) -> None:
        """Optional online learning hook (used by LinUCB contextual bandit)."""
        return None


class AlwaysLargeRouter(BaseRouter):
    policy_name = RouterPolicyType.ALWAYS_LARGE.value

    def route(
        self,
        messages: list[ChatMessage],
        quality_threshold: float = 0.72,
        medium_threshold: float = 0.45,
    ) -> RoutingDecision:
        t0 = time.perf_counter()
        _, _, feat_dict = extract_features_and_text(messages)
        return RoutingDecision(
            policy_used=self.policy_name,
            selected_tier=ModelTier.LARGE,
            p_small_succeeds=0.0,
            p_medium_succeeds=0.0,
            complexity_score=1.0,
            decision_latency_ms=(time.perf_counter() - t0) * 1000.0,
            features=feat_dict,
        )


class AlwaysSmallRouter(BaseRouter):
    policy_name = RouterPolicyType.ALWAYS_SMALL.value

    def route(
        self,
        messages: list[ChatMessage],
        quality_threshold: float = 0.72,
        medium_threshold: float = 0.45,
    ) -> RoutingDecision:
        t0 = time.perf_counter()
        _, _, feat_dict = extract_features_and_text(messages)
        return RoutingDecision(
            policy_used=self.policy_name,
            selected_tier=ModelTier.SMALL,
            p_small_succeeds=1.0,
            p_medium_succeeds=1.0,
            complexity_score=0.0,
            decision_latency_ms=(time.perf_counter() - t0) * 1000.0,
            features=feat_dict,
        )


class HeuristicLengthRouter(BaseRouter):
    """Baseline router using prompt length + simple code-fence heuristics.

    Intentionally serves as a realistic engineering baseline that struggles on
    short-but-hard math/proof prompts and long-but-easy summarization prompts.
    """

    policy_name = RouterPolicyType.HEURISTIC.value

    def route(
        self,
        messages: list[ChatMessage],
        quality_threshold: float = 0.72,
        medium_threshold: float = 0.45,
    ) -> RoutingDecision:
        t0 = time.perf_counter()
        _, _, feat = extract_features_and_text(messages)
        est_tokens = math.expm1(feat["est_tokens_log"])

        # Length-driven score: long prompts look complex, short prompts look easy
        complexity = min(1.0, max(0.0, (est_tokens / 160.0) + 0.12 * feat["code_fence_count"]))
        p_small = max(0.02, min(0.98, 1.0 - complexity))
        p_med = max(p_small, min(0.99, 1.15 - 0.85 * complexity))

        if p_small >= quality_threshold:
            tier = ModelTier.SMALL
        elif p_med >= medium_threshold:
            tier = ModelTier.MEDIUM
        else:
            tier = ModelTier.LARGE

        return RoutingDecision(
            policy_used=self.policy_name,
            selected_tier=tier,
            p_small_succeeds=round(p_small, 4),
            p_medium_succeeds=round(p_med, 4),
            complexity_score=round(complexity, 4),
            decision_latency_ms=(time.perf_counter() - t0) * 1000.0,
            features=feat,
        )


class CalibratedMLRouter(BaseRouter):
    """Dual-head calibrated ML router (word/char TF-IDF + 20 structural features).

    Predicts calibrated probabilities:
      - p_small  = P(small tier satisfies quality bar | prompt)
      - p_medium = P(medium tier satisfies quality bar | prompt)
    Thresholding these calibrated probabilities lets operators slide seamlessly along
    the Cost-vs-Accuracy Pareto frontier at runtime without retraining.
    """

    policy_name = RouterPolicyType.CALIBRATED_ML.value

    def __init__(self) -> None:
        self.word_tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=2500,
            min_df=2,
            sublinear_tf=True,
        )
        self.char_tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=1500,
            min_df=3,
            sublinear_tf=True,
        )
        self.scaler = StandardScaler()
        self.small_clf: CalibratedClassifierCV | None = None
        self.medium_clf: CalibratedClassifierCV | None = None
        self.is_fitted = False
        self.training_metrics: dict[str, Any] = {}

    def _featurize_batch(self, examples: list[RoutingExample], fit: bool) -> csr_matrix:
        texts: list[str] = []
        dense_rows: list[np.ndarray] = []
        for ex in examples:
            text, vec, _ = extract_features_and_text(ex.to_messages())
            texts.append(text)
            dense_rows.append(vec)

        x_dense = np.vstack(dense_rows)
        if fit:
            x_word = self.word_tfidf.fit_transform(texts)
            x_char = self.char_tfidf.fit_transform(texts)
            x_num = self.scaler.fit_transform(x_dense)
        else:
            x_word = self.word_tfidf.transform(texts)
            x_char = self.char_tfidf.transform(texts)
            x_num = self.scaler.transform(x_dense)

        return hstack([x_word, x_char, csr_matrix(x_num)], format="csr")

    def _featurize_single(self, messages: list[ChatMessage]) -> tuple[csr_matrix, dict[str, float]]:
        text, vec, feat_dict = extract_features_and_text(messages)
        x_word = self.word_tfidf.transform([text])
        x_char = self.char_tfidf.transform([text])
        x_num = self.scaler.transform(vec.reshape(1, -1))
        return hstack([x_word, x_char, csr_matrix(x_num)], format="csr"), feat_dict

    def fit(
        self,
        train_examples: list[RoutingExample],
        val_examples: list[RoutingExample] | None = None,
    ) -> dict[str, Any]:
        x_train = self._featurize_batch(train_examples, fit=True)
        y_small = np.array([ex.small_correct for ex in train_examples], dtype=int)
        y_medium = np.array([ex.medium_correct for ex in train_examples], dtype=int)

        base_small = LogisticRegression(C=1.6, max_iter=1000, class_weight="balanced")
        base_medium = LogisticRegression(C=1.6, max_iter=1000, class_weight="balanced")

        self.small_clf = CalibratedClassifierCV(base_small, method="sigmoid", cv=5)
        self.medium_clf = CalibratedClassifierCV(base_medium, method="sigmoid", cv=5)

        self.small_clf.fit(x_train, y_small)
        self.medium_clf.fit(x_train, y_medium)
        self.is_fitted = True

        eval_set = val_examples if val_examples is not None else train_examples
        metrics = self.evaluate(eval_set)
        self.training_metrics = metrics
        return metrics

    def evaluate(self, examples: list[RoutingExample]) -> dict[str, Any]:
        assert self.is_fitted and self.small_clf and self.medium_clf
        x_val = self._featurize_batch(examples, fit=False)
        y_small = np.array([ex.small_correct for ex in examples], dtype=int)
        y_medium = np.array([ex.medium_correct for ex in examples], dtype=int)

        p_small = self.small_clf.predict_proba(x_val)[:, 1]
        p_medium = self.medium_clf.predict_proba(x_val)[:, 1]

        return {
            "n_eval": len(examples),
            "small_head_roc_auc": round(float(roc_auc_score(y_small, p_small)), 4),
            "small_head_brier": round(float(brier_score_loss(y_small, p_small)), 4),
            "small_head_ece": round(expected_calibration_error(y_small, p_small), 4),
            "medium_head_roc_auc": round(float(roc_auc_score(y_medium, p_medium)), 4),
            "medium_head_brier": round(float(brier_score_loss(y_medium, p_medium)), 4),
            "medium_head_ece": round(expected_calibration_error(y_medium, p_medium), 4),
        }

    def route(
        self,
        messages: list[ChatMessage],
        quality_threshold: float = 0.72,
        medium_threshold: float = 0.45,
    ) -> RoutingDecision:
        if not self.is_fitted or self.small_clf is None or self.medium_clf is None:
            raise RuntimeError("CalibratedMLRouter must be fitted or loaded before routing.")

        t0 = time.perf_counter()
        x_single, feat_dict = self._featurize_single(messages)
        p_small = float(self.small_clf.predict_proba(x_single)[0, 1])
        p_medium = max(p_small, float(self.medium_clf.predict_proba(x_single)[0, 1]))
        complexity = 1.0 - (0.65 * p_small + 0.35 * p_medium)

        if p_small >= quality_threshold:
            tier = ModelTier.SMALL
        elif p_medium >= medium_threshold:
            tier = ModelTier.MEDIUM
        else:
            tier = ModelTier.LARGE

        return RoutingDecision(
            policy_used=self.policy_name,
            selected_tier=tier,
            p_small_succeeds=round(p_small, 4),
            p_medium_succeeds=round(p_medium, 4),
            complexity_score=round(max(0.0, min(1.0, complexity)), 4),
            decision_latency_ms=(time.perf_counter() - t0) * 1000.0,
            features=feat_dict,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> CalibratedMLRouter:
        router = joblib.load(path)
        if not isinstance(router, cls):
            raise TypeError(f"Expected CalibratedMLRouter in {path}, got {type(router)}")
        return router


class LinUCBBanditRouter(BaseRouter):
    """Online Disjoint LinUCB Contextual Bandit over structural prompt features.

    Uses Sherman-Morrison rank-1 inverse updates (O(d^2) per observation) so the router
    continuously adapts to workload drift and real-time cost/quality feedback.
    """

    policy_name = RouterPolicyType.LINUCB_BANDIT.value

    def __init__(self, alpha: float = 0.35, cost_lambda: float = 0.25) -> None:
        self.alpha = alpha
        self.cost_lambda = cost_lambda
        self.d = len(FEATURE_NAMES) + 1  # +1 bias term
        self.arms = [ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE]
        self.A_inv: dict[ModelTier, np.ndarray] = {
            arm: np.eye(self.d, dtype=np.float64) for arm in self.arms
        }
        self.b: dict[ModelTier, np.ndarray] = {
            arm: np.zeros(self.d, dtype=np.float64) for arm in self.arms
        }
        self.arm_pulls: dict[ModelTier, int] = {arm: 0 for arm in self.arms}
        self.scaler_mean = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        self.scaler_std = np.ones(len(FEATURE_NAMES), dtype=np.float64)

    def _context(self, vec: np.ndarray) -> np.ndarray:
        norm = (vec - self.scaler_mean) / np.where(self.scaler_std > 1e-6, self.scaler_std, 1.0)
        norm = np.clip(norm, -4.0, 4.0)
        return np.append(norm, 1.0)

    def warm_start(self, examples: list[RoutingExample]) -> None:
        """Warm-start feature normalization and bandit posteriors from offline logged data."""
        vecs = np.vstack([extract_features_and_text(ex.to_messages())[1] for ex in examples])
        self.scaler_mean = vecs.mean(axis=0)
        self.scaler_std = vecs.std(axis=0) + 1e-5

        tier_norm_cost = {ModelTier.SMALL: 0.06, ModelTier.MEDIUM: 0.25, ModelTier.LARGE: 1.0}
        for ex, vec in zip(examples, vecs, strict=True):
            x = self._context(vec)
            outcomes = {
                ModelTier.SMALL: float(ex.small_correct),
                ModelTier.MEDIUM: float(ex.medium_correct),
                ModelTier.LARGE: float(ex.large_correct),
            }
            for arm, quality in outcomes.items():
                reward = quality - self.cost_lambda * tier_norm_cost[arm]
                self._sherman_morrison_update(arm, x, reward)

    def _sherman_morrison_update(self, arm: ModelTier, x: np.ndarray, reward: float) -> None:
        A_inv = self.A_inv[arm]
        Ax = A_inv @ x
        denom = 1.0 + float(x @ Ax)
        self.A_inv[arm] = A_inv - np.outer(Ax, Ax) / denom
        self.b[arm] = self.b[arm] + reward * x
        self.arm_pulls[arm] += 1

    def route(
        self,
        messages: list[ChatMessage],
        quality_threshold: float = 0.72,
        medium_threshold: float = 0.45,
    ) -> RoutingDecision:
        t0 = time.perf_counter()
        _, vec, feat = extract_features_and_text(messages)
        x = self._context(vec)

        ucb_scores: dict[ModelTier, float] = {}
        means: dict[ModelTier, float] = {}
        for arm in self.arms:
            theta = self.A_inv[arm] @ self.b[arm]
            mean_r = float(theta @ x)
            bonus = self.alpha * math.sqrt(max(0.0, float(x @ self.A_inv[arm] @ x)))
            means[arm] = mean_r
            ucb_scores[arm] = mean_r + bonus

        chosen = max(self.arms, key=lambda a: ucb_scores[a])
        # Map expected quality proxies into [0, 1]
        p_small = max(0.0, min(1.0, means[ModelTier.SMALL] + self.cost_lambda * 0.06))
        p_medium = max(p_small, min(1.0, means[ModelTier.MEDIUM] + self.cost_lambda * 0.25))
        complexity = 1.0 - (0.65 * p_small + 0.35 * p_medium)

        return RoutingDecision(
            policy_used=self.policy_name,
            selected_tier=chosen,
            p_small_succeeds=round(p_small, 4),
            p_medium_succeeds=round(p_medium, 4),
            complexity_score=round(max(0.0, min(1.0, complexity)), 4),
            decision_latency_ms=(time.perf_counter() - t0) * 1000.0,
            features=feat,
        )

    def update_feedback(
        self,
        messages: list[ChatMessage],
        tier: ModelTier,
        reward: float,
    ) -> None:
        _, vec, _ = extract_features_and_text(messages)
        x = self._context(vec)
        self._sherman_morrison_update(tier, x, reward)
