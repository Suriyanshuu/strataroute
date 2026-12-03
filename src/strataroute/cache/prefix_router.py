"""Prefix-aware Consistent Hashing with Bounded Loads for vLLM/SGLang KV-cache locality.

Implements Mirrokni, Thorup & Zadimoghaddam's bounded-load consistent hashing over a
Ketama virtual-node ring:
  - Routes requests sharing a system prompt / prefix hash to the same GPU replica so
    its prefix KV-cache stays hot (drastically lowering TTFT).
  - Prevents hotspot overload by capping any single replica at:
      cap = ceil((1 + epsilon) * (total_in_flight + 1) / num_replicas)
    and spilling clockwise to the next eligible replica when saturated.
"""

from __future__ import annotations

import bisect
import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass


@dataclass(frozen=True)
class ReplicaSelection:
    replica_id: str
    kv_cache_hit: bool
    spilled_for_load: bool
    replica_active_load: int


class PrefixAwareHashRing:
    """Consistent hash ring with bounded loads and per-replica KV-cache prefix tracking."""

    def __init__(
        self,
        replicas: list[str],
        load_factor: float = 1.25,
        virtual_nodes: int = 64,
        kv_cache_capacity_per_replica: int = 64,
    ) -> None:
        if not replicas:
            raise ValueError("PrefixAwareHashRing requires at least one replica.")
        if load_factor < 1.0:
            raise ValueError("load_factor must be >= 1.0")

        self.replicas = list(replicas)
        self.load_factor = load_factor
        self.virtual_nodes = virtual_nodes
        self.kv_cache_capacity = kv_cache_capacity_per_replica

        self._ring_keys: list[int] = []
        self._ring_nodes: list[str] = []
        self._active_load: dict[str, int] = {r: 0 for r in self.replicas}
        self._kv_prefixes: dict[str, OrderedDict[str, None]] = {
            r: OrderedDict() for r in self.replicas
        }

        self.total_selections = 0
        self.kv_hits = 0
        self.load_spills = 0

        self._build_ring()

    @staticmethod
    def _hash_u64(key: str) -> int:
        return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "big")

    def _build_ring(self) -> None:
        pairs: list[tuple[int, str]] = []
        for replica in self.replicas:
            for vn in range(self.virtual_nodes):
                h = self._hash_u64(f"{replica}#vn{vn}")
                pairs.append((h, replica))
        pairs.sort(key=lambda x: x[0])
        self._ring_keys = [p[0] for p in pairs]
        self._ring_nodes = [p[1] for p in pairs]

    def _capacity_cap(self) -> int:
        total_load = sum(self._active_load.values())
        avg_load = (total_load + 1) / len(self.replicas)
        return max(1, math.ceil(self.load_factor * avg_load))

    def preview_replica(self, prefix_hash: str) -> str:
        """Return primary home replica for prefix_hash without mutating state."""
        h = self._hash_u64(prefix_hash)
        idx = bisect.bisect_left(self._ring_keys, h) % len(self._ring_nodes)
        return self._ring_nodes[idx]

    def acquire(self, prefix_hash: str) -> ReplicaSelection:
        """Select the best replica for prefix_hash under bounded load and increment in-flight count."""
        h = self._hash_u64(prefix_hash)
        start_idx = bisect.bisect_left(self._ring_keys, h) % len(self._ring_nodes)
        cap = self._capacity_cap()

        visited: set[str] = set()
        chosen: str | None = None
        primary_replica = self._ring_nodes[start_idx]

        n_ring = len(self._ring_nodes)
        for offset in range(n_ring):
            candidate = self._ring_nodes[(start_idx + offset) % n_ring]
            if candidate in visited:
                continue
            visited.add(candidate)
            if self._active_load[candidate] < cap:
                chosen = candidate
                break
            if len(visited) == len(self.replicas):
                break

        if chosen is None:
            chosen = min(self.replicas, key=lambda r: self._active_load[r])

        spilled = chosen != primary_replica
        if spilled:
            self.load_spills += 1

        self._active_load[chosen] += 1
        self.total_selections += 1

        kv_map = self._kv_prefixes[chosen]
        kv_hit = prefix_hash in kv_map
        if kv_hit:
            kv_map.move_to_end(prefix_hash)
            self.kv_hits += 1
        else:
            kv_map[prefix_hash] = None
            if len(kv_map) > self.kv_cache_capacity:
                kv_map.popitem(last=False)

        return ReplicaSelection(
            replica_id=chosen,
            kv_cache_hit=kv_hit,
            spilled_for_load=spilled,
            replica_active_load=self._active_load[chosen],
        )

    def release(self, replica_id: str) -> None:
        if replica_id in self._active_load and self._active_load[replica_id] > 0:
            self._active_load[replica_id] -= 1

    def total_active_load(self) -> int:
        return sum(self._active_load.values())

    def stats(self) -> dict[str, float | int | dict[str, int]]:
        return {
            "total_selections": self.total_selections,
            "kv_hits": self.kv_hits,
            "kv_hit_rate": round(self.kv_hits / max(1, self.total_selections), 4),
            "load_spills": self.load_spills,
            "active_load_per_replica": dict(self._active_load),
        }


class RoundRobinBalancer:
    """Naive round-robin baseline balancer (ignores KV-cache prefix locality)."""

    def __init__(self, replicas: list[str], kv_cache_capacity_per_replica: int = 64) -> None:
        self.replicas = list(replicas)
        self.kv_cache_capacity = kv_cache_capacity_per_replica
        self._cursor = 0
        self._active_load: dict[str, int] = {r: 0 for r in self.replicas}
        self._kv_prefixes: dict[str, OrderedDict[str, None]] = {
            r: OrderedDict() for r in self.replicas
        }
        self.total_selections = 0
        self.kv_hits = 0

    def acquire(self, prefix_hash: str) -> ReplicaSelection:
        chosen = self.replicas[self._cursor % len(self.replicas)]
        self._cursor += 1
        self._active_load[chosen] += 1
        self.total_selections += 1

        kv_map = self._kv_prefixes[chosen]
        kv_hit = prefix_hash in kv_map
        if kv_hit:
            kv_map.move_to_end(prefix_hash)
            self.kv_hits += 1
        else:
            kv_map[prefix_hash] = None
            if len(kv_map) > self.kv_cache_capacity:
                kv_map.popitem(last=False)

        return ReplicaSelection(
            replica_id=chosen,
            kv_cache_hit=kv_hit,
            spilled_for_load=False,
            replica_active_load=self._active_load[chosen],
        )

    def release(self, replica_id: str) -> None:
        if replica_id in self._active_load and self._active_load[replica_id] > 0:
            self._active_load[replica_id] -= 1
