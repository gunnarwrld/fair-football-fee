# Serving

How the API and UI serve the model. The contract is the OpenAPI schema at `/docs` while the API runs, committed as `frontend/openapi.json`.

## Endpoints

All routes are under `/v1`.

| Method | Route | Returns |
|---|---|---|
| `GET` | `/v1/players?q=haaland` | Players matching a name, with `has_valuation` |
| `GET` | `/v1/players/{id}/valuation` | Estimate, 80% and 90% intervals, Transfermarkt value on the same date, baseline, top 5 drivers, other-features effect and the recentering adjustment |
| `POST` | `/v1/valuations` | The same for `{player_id, scenario}`, plus `changes`, `current_estimate_eur` and `change_pct` |
| `GET` | `/v1/model` | Active model, interval method, test metrics |
| `GET` | `/v1/health` | Database, Redis and model status |

Player ids are internal `players.id` values. Errors use one shape, `{"detail": {"code", "message"}}`. Invalid input is 422, an unknown player or a player outside the population is 404, and a 503 with `"code": "busy"` and `Retry-After` means the API is at capacity.

## The model is data, not code

The API image holds code and serving libraries only, installed at the versions in `constraints.txt`. The API re-reads the active model (`model_versions.is_active`) and the `data_version` from Postgres every 60 seconds, and loads the model from the read-only `artifacts/` mount. A model registered with `make register` is therefore picked up without a new image.

## Cache

Valuations use cache-aside in Redis, with a singleflight lock so that concurrent misses compute once (`X-Cache: HIT`, `MISS` or `BYPASS`). Cache keys include the model version, the data version, the response schema version and whether injury details are shown, so a new model, deploy or injury-display flag never reads old entries. Redis is an optimization, never a dependency: any Redis error gives an uncached answer, and a circuit breaker skips Redis for 30 s.

Each IP gets 120 searches (`SEARCH_RATE_LIMIT_PER_MINUTE`) and 60 what-ifs (`RATE_LIMIT_PER_MINUTE`) per clock minute by default. Set either to zero or less to disable it. A burst across a minute boundary can use twice the limit. Without Redis each worker counts separately, so the ceiling per minute is the limit times the number of workers. Each worker keeps at most 10,000 address and endpoint pairs. When full, it rejects new pairs until the next minute. When Redis recovers, its counters apply again. A refusal returns 429 with `Retry-After` in seconds. Health checks are exempt.

Tests: `test_cache_aside_computes_once_then_hits`, `test_concurrent_misses_compute_once_singleflight`, `test_dead_redis_bypasses_and_the_breaker_stops_trying_until_retry`, `test_rate_limit_fallback_is_bounded_and_recovers`, `test_a_new_model_version_never_reads_old_cache_entries`.

## Bounded work

Each worker takes at most 16 requests at once (`MAX_CONCURRENT_REQUESTS`) and waits at most 2 s for a database connection (`DB_POOL_TIMEOUT_SECONDS`). Past either limit, the API answers 503 `busy` with `Retry-After` at once instead of queueing. `/v1/health` is never refused. Requests give their database connection back before the model runs.

Tests: `test_past_the_concurrency_limit_requests_get_an_immediate_503`, `test_no_free_database_connection_is_a_503_busy_not_a_500`, `test_the_model_runs_only_after_the_database_connection_is_released`.

## What-if scenarios

`POST /v1/valuations` accepts five inputs: age, and minutes, appearances, goals and assists over the last 12 months, each limited to the training range. Counts you don't set keep their per-minute rate, and every dependent feature is recomputed with the pipeline's formulas (`src/features/whatif.py`). Injury inputs are not offered. The endpoint is limited per client IP, 60 requests a minute by default (`RATE_LIMIT_PER_MINUTE`).

## Browser, CORS and proxies

The UI fetches all data from the browser, so the per-IP limit sees each user rather than the Next.js server. CORS allows `http://localhost:3000` by default; `CORS_ORIGINS` takes a JSON list of exact origins and refuses a wildcard. Behind a reverse proxy, set `FORWARDED_ALLOW_IPS` to the proxy's address, so the client IP is taken from `X-Forwarded-For` only when a trusted proxy sent it (`test_forwarded_for_is_believed_only_from_a_trusted_proxy`). For a public host, follow the [hosting runbook](hosting.md).

## Containers

`make up` builds and starts the API (port 8000, 2 workers by default) and the UI (port 3000) with the compose profile `app`, after `make db` and `make register`. Postgres listens on host port 5433 and Redis on 6379, both bound to 127.0.0.1. `make loadtest` runs k6 inside the compose network; the results are in [the Phase 7 load test report](../reports/phase7_load_test.md).
