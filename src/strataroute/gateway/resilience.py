"""Token-bucket rate limiter and thundering-herd-safe async Circuit Breaker."""

from __future__ import annotations

import asyncio
import time
from enum import StrEnum


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpenError(RuntimeError):
    """Raised when a provider circuit is open and rejecting traffic."""


class RateLimitExceededError(RuntimeError):
    """Raised when a client exceeds its token-bucket request quota."""


class TokenBucketRateLimiter:
    """Per-client token-bucket rate limiter with monotonic refill."""

    def __init__(self, rate_per_sec: float = 120.0, burst: int = 240) -> None:
        self.rate_per_sec = rate_per_sec
        self.burst = float(burst)
        self._buckets: dict[str, tuple[float, float]] = {}

    def allow(self, client_id: str = "default", cost: float = 1.0) -> bool:
        now = time.monotonic()
        tokens, last_ts = self._buckets.get(client_id, (self.burst, now))
        elapsed = max(0.0, now - last_ts)
        tokens = min(self.burst, tokens + elapsed * self.rate_per_sec)
        if tokens < cost:
            self._buckets[client_id] = (tokens, now)
            return False
        self._buckets[client_id] = (tokens - cost, now)
        return True


class AsyncCircuitBreaker:
    """Async Circuit Breaker preventing cascading failures & HALF_OPEN thundering herds.

    Only a single probe coroutine is allowed through during HALF_OPEN via an asyncio.Lock
    so concurrent requests do not stampede a recovering upstream provider.
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 20.0,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.opened_at: float | None = None
        self._half_open_lock = asyncio.Lock()

    def _can_attempt_reset(self) -> bool:
        return (
            self.opened_at is not None
            and (time.monotonic() - self.opened_at) >= self.recovery_timeout_seconds
        )

    async def execute(self, coro_factory):
        if self.state == CircuitState.OPEN:
            if not self._can_attempt_reset():
                raise CircuitBreakerOpenError(f"Circuit '{self.name}' is OPEN.")
            # Serialize single probe in HALF_OPEN
            if self._half_open_lock.locked():
                raise CircuitBreakerOpenError(f"Circuit '{self.name}' HALF_OPEN probe in flight.")
            async with self._half_open_lock:
                self.state = CircuitState.HALF_OPEN
                return await self._run_and_record(coro_factory)

        return await self._run_and_record(coro_factory)

    async def _run_and_record(self, coro_factory):
        try:
            result = await coro_factory()
        except Exception:
            self.failure_count += 1
            if self.state == CircuitState.HALF_OPEN or self.failure_count >= self.failure_threshold:
                self.state = CircuitState.OPEN
                self.opened_at = time.monotonic()
            raise
        else:
            self.failure_count = 0
            self.state = CircuitState.CLOSED
            self.opened_at = None
            return result

    def snapshot(self) -> dict[str, str | int]:
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self.failure_count,
        }
