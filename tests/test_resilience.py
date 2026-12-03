"""Unit tests for token-bucket rate limiter and thundering-herd-safe circuit breaker."""

from __future__ import annotations

import asyncio

import pytest

from strataroute.gateway.resilience import (
    AsyncCircuitBreaker,
    CircuitBreakerOpenError,
    CircuitState,
    TokenBucketRateLimiter,
)


def test_token_bucket_rate_limiter():
    limiter = TokenBucketRateLimiter(rate_per_sec=10.0, burst=3)
    assert limiter.allow("alice")
    assert limiter.allow("alice")
    assert limiter.allow("alice")
    assert not limiter.allow("alice")
    # Separate client has independent quota
    assert limiter.allow("bob")


async def test_circuit_breaker_trips_and_recovers():
    cb = AsyncCircuitBreaker(name="test-tier", failure_threshold=2, recovery_timeout_seconds=0.05)

    async def failing_call():
        raise RuntimeError("upstream 503")

    for _ in range(2):
        with pytest.raises(RuntimeError):
            await cb.execute(failing_call)

    assert cb.state == CircuitState.OPEN
    with pytest.raises(CircuitBreakerOpenError):
        await cb.execute(failing_call)

    await asyncio.sleep(0.06)

    async def healthy_call():
        return "recovered"

    assert await cb.execute(healthy_call) == "recovered"
    assert cb.state == CircuitState.CLOSED
