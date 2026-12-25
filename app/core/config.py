"""Core configuration loader for the Intelligent LLM Gateway."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


def _load_dotenv(env_path: Path) -> None:
    """Parse a .env file into os.environ without overriding existing vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None and raw.strip() != "" else default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None and raw.strip() != "" else default


def _get_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return list(default)
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class ProviderSettings:
    """Configuration for an individual LLM provider."""

    name: str
    enabled: bool
    base_url: str
    default_model: str
    timeout_seconds: float
    api_key: str = ""
    api_version: str = ""


@dataclass(frozen=True)
class RateLimitSettings:
    """Configuration for Redis Token Bucket rate limiting."""

    enabled: bool
    redis_url: str
    bucket_capacity: int
    refill_rate_per_second: float
    tokens_per_request: int
    fail_open: bool


@dataclass(frozen=True)
class HealthSettings:
    """Configuration for provider circuit breaking and recovery."""

    failure_threshold: int
    recovery_timeout_seconds: float
    half_open_success_threshold: int
    health_check_timeout_seconds: float


@dataclass(frozen=True)
class Settings:
    """Top-level gateway settings."""

    gateway_host: str
    gateway_port: int
    log_level: str
    environment: str
    provider_priority: list[str]
    max_fallback_retries: int
    default_request_timeout: float
    otel_service_name: str
    otel_tracing_console_export: bool
    health: HealthSettings
    rate_limit: RateLimitSettings
    providers: dict[str, ProviderSettings] = field(default_factory=dict)

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "Settings":
        """Build Settings from environment variables (and optional .env file)."""
        target = Path(env_file) if env_file else Path.cwd() / ".env"
        _load_dotenv(target)

        default_timeout = _get_float("DEFAULT_REQUEST_TIMEOUT", 30.0)
        providers = {
            "openai": ProviderSettings(
                name="openai",
                enabled=_get_bool("OPENAI_ENABLED", True),
                api_key=os.getenv("OPENAI_API_KEY", ""),
                base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
                default_model=os.getenv("OPENAI_DEFAULT_MODEL", "gpt-4o-mini"),
                timeout_seconds=_get_float("OPENAI_TIMEOUT_SECONDS", min(15.0, default_timeout)),
            ),
            "anthropic": ProviderSettings(
                name="anthropic",
                enabled=_get_bool("ANTHROPIC_ENABLED", True),
                api_key=os.getenv("ANTHROPIC_API_KEY", ""),
                base_url=os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1").rstrip("/"),
                default_model=os.getenv("ANTHROPIC_DEFAULT_MODEL", "claude-3-5-haiku-latest"),
                api_version=os.getenv("ANTHROPIC_API_VERSION", "2023-06-01"),
                timeout_seconds=_get_float("ANTHROPIC_TIMEOUT_SECONDS", min(20.0, default_timeout)),
            ),
            "ollama": ProviderSettings(
                name="ollama",
                enabled=_get_bool("OLLAMA_ENABLED", True),
                api_key="",
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
                default_model=os.getenv("OLLAMA_DEFAULT_MODEL", "llama3.2"),
                timeout_seconds=_get_float("OLLAMA_TIMEOUT_SECONDS", default_timeout),
            ),
        }

        return cls(
            gateway_host=os.getenv("GATEWAY_HOST", "0.0.0.0"),
            gateway_port=_get_int("GATEWAY_PORT", 8000),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            environment=os.getenv("ENVIRONMENT", "development"),
            provider_priority=_get_list("PROVIDER_PRIORITY", ["openai", "anthropic", "ollama"]),
            max_fallback_retries=max(1, _get_int("MAX_FALLBACK_RETRIES", 3)),
            default_request_timeout=default_timeout,
            otel_service_name=os.getenv("OTEL_SERVICE_NAME", "intelligent-llm-gateway"),
            otel_tracing_console_export=_get_bool("OTEL_TRACING_CONSOLE_EXPORT", False),
            health=HealthSettings(
                failure_threshold=max(1, _get_int("HEALTH_FAILURE_THRESHOLD", 3)),
                recovery_timeout_seconds=max(1.0, _get_float("HEALTH_RECOVERY_TIMEOUT_SECONDS", 30.0)),
                half_open_success_threshold=max(1, _get_int("HEALTH_HALF_OPEN_SUCCESS_THRESHOLD", 1)),
                health_check_timeout_seconds=max(0.5, _get_float("HEALTH_CHECK_TIMEOUT_SECONDS", 5.0)),
            ),
            rate_limit=RateLimitSettings(
                enabled=_get_bool("RATE_LIMIT_ENABLED", True),
                redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
                bucket_capacity=max(1, _get_int("RATE_LIMIT_BUCKET_CAPACITY", 10)),
                refill_rate_per_second=max(0.01, _get_float("RATE_LIMIT_REFILL_RATE_PER_SECOND", 2.0)),
                tokens_per_request=max(1, _get_int("RATE_LIMIT_TOKENS_PER_REQUEST", 1)),
                fail_open=_get_bool("RATE_LIMIT_FAIL_OPEN", True),
            ),
            providers=providers,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings.from_env()

