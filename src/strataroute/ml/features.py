"""Feature engineering and prefix hashing for query complexity estimation."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import numpy as np

from strataroute.schemas import ChatMessage

_CODE_FENCE_RE = re.compile(r"```")
_CODE_SYNTAX_RE = re.compile(
    r"\b(def|class|async|await|SELECT|JOIN|GROUP BY|impl|struct|fn|template|mutex|lock|pytest|kubectl|terraform)\b|[{}()\[\];=>]"
)
_MATH_RE = re.compile(
    r"(\\[a-zA-Z]+|\b(prove|theorem|lemma|integral|derivative|eigenvalue|matrix|probability|bayes|expectation|modulo|prime|induction|recurrence|asymptotic|big-o|O\([^)]+\))\b|[=+\-*/^∑∫≤≥≠])",
    re.IGNORECASE,
)
_REASONING_RE = re.compile(
    r"\b(prove|derive|verify|optimize|trade-?off|architecture|distributed|consensus|fault[- ]tolerant|deadlock|race condition|counterexample|step[- ]by[- ]step|rigorous|formal|design a|compare and contrast|root cause|debug|complexity)\b",
    re.IGNORECASE,
)
_SIMPLE_TASK_RE = re.compile(
    r"\b(capital of|translate|summarize|rewrite|bullet points|grammar|fix typos|classify|sentiment|extract|json|csv|tldr|define|what year|who wrote|convert to|synonym|antonym|hello|hi)\b",
    re.IGNORECASE,
)
_MULTI_PART_RE = re.compile(r"(?:^|\n)\s*(?:\d+[.)]|[-*])\s+", re.MULTILINE)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

FEATURE_NAMES: list[str] = [
    "char_len_log",
    "word_count_log",
    "est_tokens_log",
    "avg_word_len",
    "lexical_diversity",
    "line_count_log",
    "turn_count",
    "system_prompt_ratio",
    "question_mark_count",
    "code_fence_count",
    "code_syntax_density",
    "math_density",
    "reasoning_cue_count",
    "simple_cue_count",
    "reasoning_minus_simple",
    "multipart_item_count",
    "number_density",
    "uppercase_ratio",
    "punctuation_density",
    "has_long_context",
]


def combine_messages_text(messages: list[ChatMessage]) -> str:
    """Concatenate user/assistant text for routing analysis (excluding boilerplate)."""
    parts = [m.content for m in messages if m.role != "system"]
    if not parts:
        parts = [m.content for m in messages]
    return "\n".join(parts).strip()


def extract_prefix_text(messages: list[ChatMessage], prefix_chars: int = 512) -> str:
    """Extract the stable prefix (system prompt + leading context) for KV-cache locality."""
    sys_parts = [m.content.strip() for m in messages if m.role == "system" and m.content.strip()]
    if sys_parts:
        prefix = "\n".join(sys_parts)
        if len(messages) > 2:
            # Include first user/assistant exchange for multi-turn KV reuse
            prefix += "\n" + messages[1].content[: prefix_chars // 2]
        return prefix[:prefix_chars]
    # Fallback: leading window of first message
    return messages[0].content.strip()[:prefix_chars]


def compute_prefix_hash(messages: list[ChatMessage], prefix_chars: int = 512) -> str:
    """Deterministic short SHA-256 prefix hash used by the prefix-aware consistent hash ring."""
    prefix = extract_prefix_text(messages, prefix_chars=prefix_chars)
    return hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:16]


def estimate_token_count(text: str) -> int:
    """Fast BPE-like token count approximation (~4 chars/token + whitespace adjustment)."""
    if not text:
        return 1
    words = len(text.split())
    return max(1, int(0.75 * words + 0.12 * len(text)))


def extract_structural_features(messages: list[ChatMessage]) -> dict[str, float]:
    """Extract 20 interpretable structural, lexical, and task-complexity features."""
    user_text = combine_messages_text(messages)
    full_text = "\n".join(m.content for m in messages)
    sys_chars = sum(len(m.content) for m in messages if m.role == "system")

    char_len = max(1, len(user_text))
    words = re.findall(r"\b\w+\b", user_text.lower())
    word_count = max(1, len(words))
    unique_words = len(set(words))
    est_tokens = estimate_token_count(user_text)
    lines = user_text.splitlines() or [""]

    code_fences = len(_CODE_FENCE_RE.findall(user_text))
    code_hits = len(_CODE_SYNTAX_RE.findall(user_text))
    math_hits = len(_MATH_RE.findall(user_text))
    reasoning_hits = len(_REASONING_RE.findall(user_text))
    simple_hits = len(_SIMPLE_TASK_RE.findall(user_text))
    multipart_hits = len(_MULTI_PART_RE.findall(user_text))
    number_hits = len(_NUMBER_RE.findall(user_text))
    upper_chars = sum(1 for c in user_text if c.isupper())
    punct_chars = sum(1 for c in user_text if c in ".,;:?!()[]{}-/\\+*=<>")

    return {
        "char_len_log": math.log1p(char_len),
        "word_count_log": math.log1p(word_count),
        "est_tokens_log": math.log1p(est_tokens),
        "avg_word_len": float(sum(len(w) for w in words)) / word_count,
        "lexical_diversity": float(unique_words) / word_count,
        "line_count_log": math.log1p(len(lines)),
        "turn_count": float(len(messages)),
        "system_prompt_ratio": float(sys_chars) / max(1, len(full_text)),
        "question_mark_count": float(user_text.count("?")),
        "code_fence_count": float(code_fences),
        "code_syntax_density": float(code_hits) / word_count,
        "math_density": float(math_hits) / word_count,
        "reasoning_cue_count": float(reasoning_hits),
        "simple_cue_count": float(simple_hits),
        "reasoning_minus_simple": float(reasoning_hits - simple_hits),
        "multipart_item_count": float(multipart_hits),
        "number_density": float(number_hits) / word_count,
        "uppercase_ratio": float(upper_chars) / char_len,
        "punctuation_density": float(punct_chars) / char_len,
        "has_long_context": 1.0 if len(full_text) > 900 else 0.0,
    }


def feature_dict_to_vector(features: dict[str, float]) -> np.ndarray:
    """Convert feature dict to fixed-order float64 numpy array."""
    return np.array([features[name] for name in FEATURE_NAMES], dtype=np.float64)


def extract_features_and_text(messages: list[ChatMessage]) -> tuple[str, np.ndarray, dict[str, float]]:
    """Return combined text, numeric feature vector, and human-readable feature dict."""
    text = combine_messages_text(messages)
    feat_dict = extract_structural_features(messages)
    return text, feature_dict_to_vector(feat_dict), feat_dict


def format_feature_summary(features: dict[str, float]) -> dict[str, Any]:
    """Round feature values for clean API responses."""
    return {k: round(v, 4) for k, v in features.items()}
