"""Redis-backed atomic Token Bucket rate limiter."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

from app.core.config import RateLimitSettings
from app.core.exceptions import GatewayError, RateLimitExceededError

logger = logging.getLogger("llm_gateway.rate_limiter")

# Atomic Lua script for Redis Token Bucket rate limiting.
# Returning strings for floats avoids Lua->RESP integer truncation of fractional tokens.
TOKEN_BUCKET_LUA_SCRIPT = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])
local requested = tonumber(ARGV[3])
local now = tonumber(ARGV[4])
local ttl = tonumber(ARGV[5])

local data = redis.call("HMGET", key, "tokens", "last_refill")
local tokens = tonumber(data[1])
local last_refill = tonumber(data[2])

if tokens == nil or last_refill == nil then
    tokens = capacity
    last_refill = now
else
    local elapsed = math.max(0, now - last_refill)
    tokens = math.min(capacity, tokens + (elapsed * refill_rate))
    last_refill = now
end

local allowed = 0
local retry_after = 0.0
if tokens >= requested then
    tokens = tokens - requested
    allowed = 1
else
    local deficit = requested - tokens
    if refill_rate > 0 then
        retry_after = deficit / refill_rate
    else
        retry_after = 60.0
    end
end

redis.call("HSET", key, "tokens", tostring(tokens), "last_refill", tostring(last_refill))
redis.call("EXPIRE", key, ttl)

return { allowed, tostring(tokens), tostring(retry_after) }
"""


@dataclass(frozen=True)
class RateLimitResult:
    """Outcome of a token bucket consumption attempt."""

    allowed: bool
    remaining_tokens: float
    capacity: int
    retry_after_seconds: float = 0.0
    bypassed: bool = False


class RedisTokenBucketRateLimiter:
    """Distributed, concurrency-safe Token Bucket rate limiter using Redis Lua scripts."""

    def __init__(
        self,
        settings: RateLimitSettings,
        *,
        redis_client: Any | None = None,
        clock: Callable[[], float] = time.time,
        key_prefix: str = "llm_gateway:ratelimit:",
    ) -> None:
        self.settings = settings
        self._redis = redis_client
        self._owns_client = redis_client is None
        self._clock = clock
        self._key_prefix = key_prefix
        self._script: Any | None = None
        self.total_checked = 0
        self.total_rejected = 0
        self.total_redis_errors = 0

    async def _get_client(self) -> Any:
        if self._redis is None:
            import redis.asyncio as aioredis

            self._redis = aioredis.from_url(
                self.settings.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=1.0,
            )
        return self._redis

    async def close(self) -> None:
        """Close the owned Redis connection pool."""
        if self._redis is not None and self._owns_client:
            await self._redis.aclose()
            self._redis = None
            self._script = None

    def _bucket_key(self, caller_id: str) -> str:
        sanitized = caller_id.strip() or "anonymous"
        return f"{self._key_prefix}{sanitized}"

    def _compute_ttl(self) -> int:
        if self.settings.refill_rate_per_second <= 0:
            return 3600
        full_refill = self.settings.bucket_capacity / self.settings.refill_rate_per_second
        return max(60, int(math.ceil(full_refill * 2)))

    async def check_connection(self) -> bool:
        """Ping Redis to verify connectivity."""
        if not self.settings.enabled:
            return True
        try:
            client = await self._get_client()
            pong = await client.ping()
            return bool(pong)
        except Exception as exc:
            logger.debug("Redis ping failed: %s", exc)
            return False

    async def consume(self, caller_id: str, tokens: int | None = None) -> RateLimitResult:
        """Attempt to consume tokens for caller_id; raise RateLimitExceededError when empty."""
        requested = tokens if tokens is not None else self.settings.tokens_per_request
        if not self.settings.enabled:
            return RateLimitResult(
                allowed=True,
                remaining_tokens=float(self.settings.bucket_capacity),
                capacity=self.settings.bucket_capacity,
                bypassed=True,
            )

        self.total_checked += 1
        key = self._bucket_key(caller_id)
        now = self._clock()
        ttl = self._compute_ttl()

        try:
            client = await self._get_client()
            if self._script is None and hasattr(client, "register_script"):
                self._script = client.register_script(TOKEN_BUCKET_LUA_SCRIPT)

            args = [
                str(self.settings.bucket_capacity),
                str(self.settings.refill_rate_per_second),
                str(requested),
                f"{now:.6f}",
                str(ttl),
            ]
            if self._script is not None:
                raw = await self._script(keys=[key], args=args)
            else:
                raw = await client.eval(TOKEN_BUCKET_LUA_SCRIPT, 1, key, *args)

            allowed = int(raw[0]) == 1
            remaining = float(raw[1])
            retry_after = float(raw[2])

        except Exception as exc:
            self.total_redis_errors += 1
            logger.warning("Redis rate limiter error for '%s': %s", caller_id, exc)
            if self.settings.fail_open:
                return RateLimitResult(
                    allowed=True,
                    remaining_tokens=float(self.settings.bucket_capacity),
                    capacity=self.settings.bucket_capacity,
                    bypassed=True,
                )
            raise GatewayError(
                "Rate limiting backend (Redis) is unavailable.",
                details={"reason": str(exc)},
            ) from exc

        if not allowed:
            self.total_rejected += 1
            raise RateLimitExceededError(
                message=(
                    f"Rate limit exceeded for '{caller_id}'. "
                    f"Retry after {retry_after:.2f}s."
                ),
                retry_after_seconds=retry_after,
                remaining_tokens=remaining,
                capacity=self.settings.bucket_capacity,
            )

        return RateLimitResult(
            allowed=True,
            remaining_tokens=remaining,
            capacity=self.settings.bucket_capacity,
            retry_after_seconds=0.0,
        )

    async def get_available_tokens(self, caller_id: str) -> float | None:
        """Inspect current refilled token count for a caller without consuming tokens."""
        if not self.settings.enabled:
            return float(self.settings.bucket_capacity)
        try:
            client = await self._get_client()
            key = self._bucket_key(caller_id)
            data = await client.hmget(key, "tokens", "last_refill")
            if not data or data[0] is None or data[1] is None:
                return float(self.settings.bucket_capacity)
            tokens = float(data[0])
            last_refill = float(data[1])
            elapsed = max(0.0, self._clock() - last_refill)
            return min(
                float(self.settings.bucket_capacity),
                tokens + (elapsed * self.settings.refill_rate_per_second),
            )
        except Exception as exc:
            logger.debug("Unable to inspect token bucket for %s: %s", caller_id, exc)
            return None

    def get_stats(self) -> dict[str, Any]:
        """Return rate limiter configuration and counters for admin stats."""
        return {
            "enabled": self.settings.enabled,
            "bucket_capacity": self.settings.bucket_capacity,
            "refill_rate_per_second": self.settings.refill_rate_per_second,
            "tokens_per_request": self.settings.tokens_per_request,
            "fail_open": self.settings.fail_open,
            "total_checked": self.total_checked,
            "total_rejected": self.total_rejected,
            "total_redis_errors": self.total_redis_errors,
        }

