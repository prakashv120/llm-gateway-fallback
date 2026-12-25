"""Unit tests for the Redis Token Bucket rate limiter."""

from __future__ import annotations

import asyncio

import pytest

from app.core.config import RateLimitSettings
from app.core.exceptions import GatewayError, RateLimitExceededError
from app.rate_limiter.token_bucket import RedisTokenBucketRateLimiter
from tests.conftest import InMemoryAsyncRedis


def _settings(capacity: int = 5, refill: float = 1.0, *, fail_open: bool = True) -> RateLimitSettings:
    return RateLimitSettings(
        enabled=True,
        redis_url="redis://localhost:6379/0",
        bucket_capacity=capacity,
        refill_rate_per_second=refill,
        tokens_per_request=1,
        fail_open=fail_open,
    )


@pytest.mark.asyncio
async def test_token_bucket_exhaustion_and_refill() -> None:
    now = [100.0]
    limiter = RedisTokenBucketRateLimiter(
        _settings(capacity=3, refill=1.0),
        redis_client=InMemoryAsyncRedis(),
        clock=lambda: now[0],
    )

    # Consume all 3 initial tokens
    for expected_remaining in (2.0, 1.0, 0.0):
        res = await limiter.consume("user:alice")
        assert res.allowed is True
        assert res.remaining_tokens == pytest.approx(expected_remaining)

    # 4th request rejected immediately
    with pytest.raises(RateLimitExceededError) as exc_info:
        await limiter.consume("user:alice")
    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after_seconds == pytest.approx(1.0)

    # Different user still has full bucket
    bob_res = await limiter.consume("user:bob")
    assert bob_res.allowed is True
    assert bob_res.remaining_tokens == pytest.approx(2.0)

    # Advance clock by 2 seconds -> refills 2 tokens for alice
    now[0] += 2.0
    alice_after = await limiter.consume("user:alice")
    assert alice_after.allowed is True
    assert alice_after.remaining_tokens == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_token_bucket_concurrency_safety() -> None:
    limiter = RedisTokenBucketRateLimiter(
        _settings(capacity=5, refill=0.5),
        redis_client=InMemoryAsyncRedis(),
        clock=lambda: 500.0,
    )

    async def attempt() -> bool:
        try:
            await limiter.consume("key:concurrent-client")
            return True
        except RateLimitExceededError:
            return False

    outcomes = await asyncio.gather(*[attempt() for _ in range(12)])
    assert sum(1 for ok in outcomes if ok) == 5
    assert sum(1 for ok in outcomes if not ok) == 7
    assert limiter.total_rejected == 7


@pytest.mark.asyncio
async def test_token_bucket_fail_open_and_fail_closed() -> None:
    broken_redis = InMemoryAsyncRedis(fail_on_command=True)

    open_limiter = RedisTokenBucketRateLimiter(
        _settings(fail_open=True),
        redis_client=broken_redis,
    )
    res = await open_limiter.consume("user:1")
    assert res.allowed is True
    assert res.bypassed is True
    assert open_limiter.total_redis_errors == 1

    closed_limiter = RedisTokenBucketRateLimiter(
        _settings(fail_open=False),
        redis_client=broken_redis,
    )
    with pytest.raises(GatewayError) as exc_info:
        await closed_limiter.consume("user:1")
    assert exc_info.value.status_code == 500

