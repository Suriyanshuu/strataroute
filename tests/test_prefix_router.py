"""Unit tests for Prefix-Aware Consistent Hashing with Bounded Loads."""

from __future__ import annotations

from strataroute.cache.prefix_router import PrefixAwareHashRing


def test_prefix_affinity_under_normal_load():
    ring = PrefixAwareHashRing(replicas=["gpu-0", "gpu-1", "gpu-2", "gpu-3"], load_factor=1.25)

    first = ring.acquire("sys-prefix-alpha")
    assert not first.kv_cache_hit
    ring.release(first.replica_id)

    second = ring.acquire("sys-prefix-alpha")
    assert second.replica_id == first.replica_id
    assert second.kv_cache_hit
    ring.release(second.replica_id)


def test_bounded_load_spills_hot_prefix_across_replicas():
    ring = PrefixAwareHashRing(replicas=["gpu-0", "gpu-1", "gpu-2", "gpu-3"], load_factor=1.25)

    # Acquire 12 concurrent requests for the EXACT same hot prefix without releasing
    selections = [ring.acquire("hotspot-prefix") for _ in range(12)]
    chosen_replicas = {s.replica_id for s in selections}

    # Bounded-load hashing (cap = ceil(1.25 * avg_load) = 4 at n=12 across 4 replicas)
    # must spill across at least 3 replicas rather than pinning all 12 to one hotspot.
    assert len(chosen_replicas) >= 3
    assert max(ring._active_load.values()) <= 4
    assert ring.load_spills > 0

    for s in selections:
        ring.release(s.replica_id)
    assert ring.total_active_load() == 0
