# Intelligent LLM Gateway with Smart Fallbacks

A production-quality, centralized FastAPI gateway that provides applications with a unified API across **OpenAI**, **Anthropic**, and **Ollama**, featuring **circuit-breaker smart fallbacks**, **atomic Redis Token Bucket rate limiting**, and full **OpenTelemetry + Prometheus + Grafana** observability.

---

## 1. Problem Statement

Applications integrating directly with individual LLM APIs suffer from tight vendor coupling, brittle error handling, and service outages whenever an upstream provider hits rate limits (`429`), experiences timeouts, or suffers API downtime (`5xx`).

This gateway decouples client applications from provider-specific schemas and failure modes by:
- Exposing a single normalized `POST /v1/chat/completions` contract.
- Automatically failing over across prioritized providers (`OpenAI -> Anthropic -> Ollama`).
- Tracking provider health via a state-machine circuit breaker so unhealthy providers are skipped until recovery cooldown elapses.
- Enforcing distributed, race-free per-caller rate limits in Redis using an atomic Lua Token Bucket.
- Exporting OpenTelemetry traces and Prometheus metrics visualized in Grafana.

---

## 2. Strict Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Backend** | Python 3.11+, FastAPI, Uvicorn, HTTPX, Standard Library |
| **Rate Limiting** | Redis + Atomic Lua Token Bucket Algorithm |
| **Observability** | OpenTelemetry SDK + FastAPI Instrumentation + Prometheus Exporter |
| **Monitoring Dashboards** | Grafana + Prometheus |
| **LLM Providers** | OpenAI API, Anthropic Messages API, Ollama Local LLM |

---

## 3. Architecture & Request Lifecycle

```text
Client Application
       |
       v
FastAPI LLM Gateway (OpenTelemetry Root Span)
       |
       v
Redis Token Bucket (Atomic Lua EVAL) ---> HTTP 429 (Retry-After) if exhausted
       |
       v
Smart Provider Router (Priority + Model-Family Matching + Circuit Breaker)
       |
       +------ 1. OpenAI    (/v1/chat/completions)
       |
       +------ 2. Anthropic (/v1/messages)
       |
       +------ 3. Ollama    (/api/chat)
       |
       v
Fallback Handler (Normalized Response + Attempt History + Health Updates)
       |
       v
Client Application  <---  Prometheus (/metrics) ---> Grafana Dashboards
```

### Project Structure

```text
llm-gateway/
├── app/
│   ├── main.py                  # FastAPI app factory, lifespan, /metrics, exception handlers
│   ├── api/
│   │   ├── chat.py              # POST /v1/chat/completions & caller identity resolution
│   │   ├── health.py            # GET /health & GET /health/providers
│   │   └── admin.py             # GET /admin/providers & GET /admin/stats
│   ├── core/
│   │   ├── config.py            # Environment & .env configuration loader
│   │   ├── router.py            # SmartProviderRouter & ProviderHealthTracker circuit breaker
│   │   ├── fallback.py          # FallbackHandler orchestrator & response builder
│   │   └── exceptions.py        # Typed gateway & provider exception hierarchy
│   ├── providers/
│   │   ├── base.py              # BaseLLMProvider ABC, timeout/error mapping, model resolution
│   │   ├── openai.py            # OpenAI Chat Completions adapter
│   │   ├── anthropic.py         # Anthropic Messages adapter (system prompt extraction)
│   │   └── ollama.py            # Ollama local /api/chat adapter
│   ├── rate_limiter/
│   │   └── token_bucket.py      # Redis Lua Token Bucket implementation
│   ├── observability/
│   │   ├── tracing.py           # OpenTelemetry TracerProvider & span helpers
│   │   └── metrics.py           # OpenTelemetry Meter -> PrometheusMetricReader bridge
│   └── schemas/
│       ├── request.py           # Validated request Pydantic models
│       └── response.py          # Normalized response, health, and admin models
├── prometheus/
│   └── prometheus.yml           # Prometheus scrape configuration
├── grafana/
│   ├── dashboards/
│   │   └── llm-gateway-dashboard.json
│   └── provisioning/
│       ├── datasources/prometheus.yml
│       └── dashboards/dashboards.yml
├── tests/
│   ├── conftest.py
│   ├── test_providers.py
│   ├── test_rate_limiter.py
│   └── test_gateway_scenarios.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 4. How Smart Fallback Works

1. **Provider Ordering (`SmartProviderRouter`)**:
   - If the request specifies `provider` (e.g. `"anthropic"`), that provider is tried first, followed by remaining providers in `PROVIDER_PRIORITY`.
   - Otherwise, if `model` clearly maps to a provider prefix (e.g. `claude-*` -> Anthropic, `llama*`/`mistral*` -> Ollama), that provider is prioritized first.
   - Otherwise, the configured `PROVIDER_PRIORITY` order (`openai,anthropic,ollama`) is used.

2. **Automatic Cross-Provider Model Translation**:
   - When falling back from `gpt-4o-mini` on OpenAI to Anthropic or Ollama, `BaseLLMProvider.resolve_model(..., is_fallback=True)` translates incompatible model IDs to each fallback provider's configured `default_model` (e.g., `claude-3-5-haiku-latest` or `llama3.2`).

3. **Circuit-Breaker Health Tracking (`ProviderHealthTracker`)**:
   - **Healthy**: Provider accepts traffic normally.
   - **Degraded**: Provider has failed `< HEALTH_FAILURE_THRESHOLD` consecutive times.
   - **Unhealthy (Circuit Open)**: After `HEALTH_FAILURE_THRESHOLD` consecutive failures (timeouts, `429`, `5xx`, network errors), the provider is skipped immediately for `HEALTH_RECOVERY_TIMEOUT_SECONDS`.
   - **Half-Open (Automatic Recovery)**: Once the cooldown expires, the router permits a probe request. On success (`HEALTH_HALF_OPEN_SUCCESS_THRESHOLD`), the circuit closes back to `healthy`. On failure, it re-opens immediately.

4. **Bounded Retries**:
   - Retries are strictly capped at `1 + MAX_FALLBACK_RETRIES` attempts. If all eligible providers fail, the gateway returns `HTTP 503` with per-provider failure details.

---

## 5. How Redis Token Bucket Rate Limiting Works

Rate limiting is implemented in [`app/rate_limiter/token_bucket.py`](app/rate_limiter/token_bucket.py) using an **atomic Redis Lua script** (`EVAL` / `EVALSHA`):

1. Caller identity is resolved in priority order from `X-API-Key` -> `Authorization: Bearer <token>` -> `body.user` -> client IP.
2. Each caller maps to a Redis hash `llm_gateway:ratelimit:<caller_id>` storing `tokens` and `last_refill`.
3. Inside a single atomic Lua execution:
   - Elapsed time since `last_refill` refills tokens at `RATE_LIMIT_REFILL_RATE_PER_SECOND`, capped at `RATE_LIMIT_BUCKET_CAPACITY`.
   - If `tokens >= RATE_LIMIT_TOKENS_PER_REQUEST`, tokens are deducted and the request proceeds.
   - Otherwise, the script returns `allowed = 0` and exact `retry_after = deficit / refill_rate`.
   - Bucket TTL is refreshed via `EXPIRE` to prevent unbounded key growth.
4. Rejected requests return **HTTP 429** with `Retry-After`, `X-RateLimit-Remaining`, and `X-RateLimit-Limit` headers.
5. Because Redis executes Lua scripts single-threaded and atomically, concurrent requests never race or overdraw tokens.

---

## 6. Setup & Configuration

### 6.1 Python Environment

```powershell
cd C:\Users\TECHVITY\.gemini\antigravity\scratch\llm-gateway
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` to add your `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and local `OLLAMA_BASE_URL`.

### 6.2 Key Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PROVIDER_PRIORITY` | `openai,anthropic,ollama` | Comma-separated primary/fallback order |
| `MAX_FALLBACK_RETRIES` | `3` | Maximum fallback attempts after primary failure |
| `HEALTH_FAILURE_THRESHOLD` | `3` | Consecutive failures before opening circuit |
| `HEALTH_RECOVERY_TIMEOUT_SECONDS` | `30.0` | Cooldown before `unhealthy` -> `half_open` |
| `OPENAI_API_KEY` | *(empty)* | OpenAI API secret key |
| `OPENAI_TIMEOUT_SECONDS` | `15.0` | Per-request timeout for OpenAI |
| `ANTHROPIC_API_KEY` | *(empty)* | Anthropic API secret key |
| `ANTHROPIC_TIMEOUT_SECONDS` | `20.0` | Per-request timeout for Anthropic |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL |
| `RATE_LIMIT_BUCKET_CAPACITY` | `10` | Maximum burst tokens per caller |
| `RATE_LIMIT_REFILL_RATE_PER_SECOND` | `2.0` | Token refill rate per second |
| `RATE_LIMIT_FAIL_OPEN` | `true` | Allow traffic if Redis is unreachable |

---

## 7. Windows PowerShell Commands to Run the Stack

Open separate PowerShell terminals (or run Redis/Prometheus/Grafana via Docker or native Windows binaries):

### Terminal 1 — Start Redis (Docker on Windows, or native `redis-server.exe`)
```powershell
docker run --name llm-gateway-redis -p 6379:6379 --rm redis:7-alpine
```
*(If using a native Windows Redis/Memurai install: `redis-server.exe`)*

### Terminal 2 — Start Ollama (Optional local fallback LLM)
```powershell
ollama serve
# In another shell, pull the configured model once:
ollama pull llama3.2
```

### Terminal 3 — Start the FastAPI LLM Gateway
```powershell
cd C:\Users\TECHVITY\.gemini\antigravity\scratch\llm-gateway
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Terminal 4 — Start Prometheus
If running native Windows `prometheus.exe`:
```powershell
cd C:\Users\TECHVITY\.gemini\antigravity\scratch\llm-gateway
prometheus.exe --config.file=prometheus\prometheus.yml
```
If running Prometheus via Docker on Windows (update `targets` in `prometheus/prometheus.yml` to `["host.docker.internal:8000"]`):
```powershell
docker run --name llm-gateway-prometheus -p 9090:9090 --rm `
  -v "C:\Users\TECHVITY\.gemini\antigravity\scratch\llm-gateway\prometheus\prometheus.yml:/etc/prometheus/prometheus.yml" `
  prom/prometheus:latest
```

### Terminal 5 — Start Grafana
If running native Windows `grafana-server.exe`:
```powershell
grafana-server.exe --homepath "C:\Program Files\GrafanaLabs\grafana"
```
If running Grafana via Docker on Windows (auto-provisions datasource and dashboard):
```powershell
docker run --name llm-gateway-grafana -p 3000:3000 --rm `
  -v "C:\Users\TECHVITY\.gemini\antigravity\scratch\llm-gateway\grafana\provisioning:/etc/grafana/provisioning" `
  -v "C:\Users\TECHVITY\.gemini\antigravity\scratch\llm-gateway\grafana\dashboards:/etc/grafana/provisioning/dashboards" `
  grafana/grafana-oss:latest
```
*(If Grafana runs in Docker and Prometheus runs on host/another container, set the Prometheus datasource URL to `http://host.docker.internal:9090` in Grafana or `grafana/provisioning/datasources/prometheus.yml`.)*

---

## 8. API Endpoints & Examples

### `POST /v1/chat/completions`

```powershell
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/v1/chat/completions" `
  -Headers @{ "X-API-Key" = "app-client-1"; "Content-Type" = "application/json" } `
  -Body '{"messages":[{"role":"user","content":"Explain token bucket rate limiting."}],"temperature":0.4,"max_tokens":150}'
```

Normalized response:
```json
{
  "id": "chatcmpl-9f2c1a...",
  "object": "chat.completion",
  "created": 1735150000,
  "model": "claude-3-5-haiku-latest",
  "provider": "anthropic",
  "fallback_used": true,
  "attempts": 2,
  "attempt_history": [
    {
      "provider": "openai",
      "status": "failed",
      "latency_ms": 1502.14,
      "error_type": "timeout",
      "reason": "Provider 'openai' timed out after 15.00s"
    },
    {
      "provider": "anthropic",
      "status": "success",
      "latency_ms": 420.88,
      "error_type": null,
      "reason": null
    }
  ],
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "A token bucket controls burst and sustained request rates..."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 14,
    "completion_tokens": 48,
    "total_tokens": 62
  },
  "latency_ms": 1924.3,
  "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736"
}
```

### Other Endpoints
- `GET /health` — Aggregate gateway status, healthy provider count, Redis status, uptime.
- `GET /health/providers` (`?probe=true` for live upstream probes) — Circuit-breaker states & failure counts per provider.
- `GET /metrics` — Prometheus exposition format (`llm_gateway_requests_total`, `llm_gateway_provider_requests_total`, `llm_gateway_provider_failures_total`, `llm_gateway_fallback_attempts_total`, `llm_gateway_fallback_success_total`, `llm_gateway_rate_limit_rejections_total`, `llm_gateway_request_duration_milliseconds_*`, `llm_gateway_provider_duration_milliseconds_*`, `llm_gateway_provider_available`).
- `GET /admin/providers` — Priority rank, sanitized URLs/models/timeouts (no secrets), and live health states.
- `GET /admin/stats` — Live gateway totals, fallback counts, rate-limit rejections, and per-provider latency/error breakdowns.

---

## 9. Grafana Dashboard Setup

The dashboard in [`grafana/dashboards/llm-gateway-dashboard.json`](grafana/dashboards/llm-gateway-dashboard.json) provides:
- **Total LLM Requests** & **Success Rate (%)**
- **Average Request Latency** (Gateway vs Provider breakdown)
- **Provider Availability** (`UP` / `UNHEALTHY`)
- **Requests per Provider** & **Total Requests by Provider**
- **Success vs Failure Rate**
- **Fallback Frequency & Rate-Limit Rejections (429)**
- **Provider Error Distribution** (by `provider` and `error_type`)

If importing manually in Grafana (`http://localhost:3000`, default login `admin` / `admin`):
1. Add a **Prometheus** data source pointing to `http://localhost:9090`.
2. Go to **Dashboards -> New -> Import** and upload `grafana/dashboards/llm-gateway-dashboard.json`.

---

## 10. Running Tests

```powershell
cd C:\Users\TECHVITY\.gemini\antigravity\scratch\llm-gateway
.\.venv\Scripts\python.exe -m pytest -v
```

Covered scenarios in `tests/test_gateway_scenarios.py`, `tests/test_providers.py`, and `tests/test_rate_limiter.py`:
1. OpenAI responds successfully.
2. OpenAI fails -> Anthropic handles the request.
3. OpenAI and Anthropic fail -> Ollama handles the request.
4. All providers unavailable -> HTTP 503 with attempt audit trail.
5. Redis token bucket limit exceeded -> HTTP 429 with `Retry-After` and rejection metrics.
6. Provider timeout triggers automatic fallback.
7. Unhealthy provider trips circuit breaker, is skipped, then recovers automatically to `healthy` after cooldown.
8. Prometheus `/metrics` and `/admin/stats` accurately reflect requests, fallbacks, failures, latencies, and rate limits.

