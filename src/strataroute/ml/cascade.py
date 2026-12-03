"""Confidence-based response verifier for small -> medium -> large cascading."""

from __future__ import annotations

import re
from dataclasses import dataclass

from strataroute.config import ModelTier
from strataroute.schemas import ChatMessage

_HEDGING_RE = re.compile(
    r"\b(i am not sure|i'm not sure|cannot verify|uncertain|might be wrong|as an ai|i cannot solve|unable to prove|hard to say|not enough information)\b",
    re.IGNORECASE,
)
_CODE_REQUEST_RE = re.compile(r"\b(write|implement|code|function|sql|script|rewrite)\b", re.IGNORECASE)
_JSON_REQUEST_RE = re.compile(r"\bjson\b", re.IGNORECASE)


@dataclass(frozen=True)
class CascadeVerdict:
    confidence: float
    should_escalate: bool
    next_tier: ModelTier | None
    reason: str | None


def next_tier_up(tier: ModelTier) -> ModelTier | None:
    if tier == ModelTier.SMALL:
        return ModelTier.MEDIUM
    if tier == ModelTier.MEDIUM:
        return ModelTier.LARGE
    return None


def evaluate_response_confidence(
    messages: list[ChatMessage],
    response_text: str,
    current_tier: ModelTier,
    threshold: float = 0.58,
    model_logprob_confidence: float | None = None,
) -> CascadeVerdict:
    """Estimate output quality/confidence and decide whether to cascade to a stronger tier.

    Combines model logprob confidence (when supplied by vLLM/provider/simulator) with
    structural verification checks (hedging/refusal, requested code/JSON structure, truncation).
    """
    nxt = next_tier_up(current_tier)
    if nxt is None:
        return CascadeVerdict(confidence=1.0, should_escalate=False, next_tier=None, reason=None)

    score = model_logprob_confidence if model_logprob_confidence is not None else 0.85
    reasons: list[str] = []

    user_prompt = "\n".join(m.content for m in messages if m.role == "user")
    clean = response_text.strip()

    if len(clean) < 16:
        score -= 0.45
        reasons.append("response_too_short")

    hedges = len(_HEDGING_RE.findall(clean))
    if hedges > 0:
        score -= min(0.45, 0.28 * hedges)
        reasons.append("hedging_or_refusal_detected")

    if _CODE_REQUEST_RE.search(user_prompt) and "```" not in clean and "def " not in clean and "SELECT " not in clean.upper():
        score -= 0.25
        reasons.append("missing_expected_code_structure")

    if _JSON_REQUEST_RE.search(user_prompt) and "{" not in clean:
        score -= 0.25
        reasons.append("missing_expected_json_structure")

    confidence = max(0.0, min(1.0, score))
    if confidence < threshold:
        reason = ",".join(reasons) if reasons else "low_model_confidence"
        return CascadeVerdict(
            confidence=round(confidence, 4),
            should_escalate=True,
            next_tier=nxt,
            reason=reason,
        )

    return CascadeVerdict(
        confidence=round(confidence, 4),
        should_escalate=False,
        next_tier=None,
        reason=None,
    )
