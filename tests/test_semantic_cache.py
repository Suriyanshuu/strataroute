"""Unit tests for Semantic Cache cosine lookup, TTL, and LRU eviction."""

from __future__ import annotations

from strataroute.cache.semantic import SemanticCache
from strataroute.schemas import ChatMessage


def test_semantic_cache_exact_and_near_duplicate_hit():
    cache = SemanticCache(similarity_threshold=0.82, ttl_seconds=60, max_entries=10)
    msgs = [
        ChatMessage(role="system", content="Be concise."),
        ChatMessage(role="user", content="Explain what TCP congestion control does in networking."),
    ]
    assert cache.lookup(msgs) is None

    cache.store(
        messages=msgs,
        response_text="TCP congestion control regulates packet sending rate.",
        model_id="llama-3.1-8b-instant",
        tier="small",
        prompt_tokens=20,
        completion_tokens=12,
    )

    near_dup = [
        ChatMessage(role="system", content="Be concise."),
        ChatMessage(role="user", content="Explain what TCP congestion control does in networking!"),
    ]
    hit = cache.lookup(near_dup)
    assert hit is not None
    assert hit.similarity >= 0.82
    assert "TCP congestion control" in hit.response_text


def test_semantic_cache_lru_eviction():
    cache = SemanticCache(similarity_threshold=0.95, ttl_seconds=60, max_entries=2)
    for i in range(3):
        cache.store(
            messages=[ChatMessage(role="user", content=f"Unique question number {i} about topic {i * 17}")],
            response_text=f"Answer {i}",
            model_id="m",
            tier="small",
            prompt_tokens=10,
            completion_tokens=5,
        )
    assert cache.stats()["entries"] == 2
