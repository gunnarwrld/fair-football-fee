# Hosting runbook

How to run the API and the UI on a public host. **Nothing is hosted today:** these steps have not been tried on a live host, and no provider has been chosen. The local setup is `make up` ([serving](serving.md)).

## What the host must offer

| Part | Need |
|---|---|
| Postgres 16 | Managed or self-run, reachable by the API and by the computer that loads the data. Allow at least 15 connections per API worker (a pool of 5 plus 10 extra), so 30 for the default 2 workers |
| Redis 7 | Reachable by the API only. A small one is enough: compose uses 256 MB with `allkeys-lru`. It holds only cache entries and counters, so it needs no backup |
| API container | Built from `Dockerfile.api`. It listens on port 8000, which is fixed in the image |
| Read-only volume | Holds `artifacts/` and is mounted at `/app/artifacts` |
| UI container | Built from `frontend/Dockerfile`. It listens on port 3000 and never talks to the API itself |
| HTTPS proxy | In front of both. It must add the caller's address to `X-Forwarded-For` |

Fly.io and Render are two examples of hosts that run containers. Check their current terms for each row before choosing.

## Environment variables

Start from [`hosted.env.example`](hosted.env.example). A test checks that the file is valid and names only variables that the API reads.

| Variable | Required | Default | Without it |
|---|---|---|---|
| `DATABASE_URL` | Yes | Postgres on `localhost:5433` | `/v1/health` answers 503 with `database unreachable`, and no valuation is served. Keep the `postgresql+psycopg://` prefix, and add `?sslmode=require` when the database is reached over a network you don't control |
| `CORS_ORIGINS` | Yes | `["http://localhost:3000"]` | The browser blocks every answer to the hosted UI |
| `FORWARDED_ALLOW_IPS` | Yes, behind a proxy | `127.0.0.1` | All users share the same search and what-if limits, because each request seems to come from the proxy |
| `REDIS_URL` | Advised | `redis://localhost:6379/0` | The API still answers, but computes every valuation (`X-Cache: BYPASS`) and counts searches and what-ifs separately in each worker. Use `rediss://` for TLS |
| `WEB_CONCURRENCY` | No | 2 (set in the image) | Number of worker processes. Each one loads the model and has its own connection pool |
| `SEARCH_RATE_LIMIT_PER_MINUTE` | No | 120 | Searches per minute and client address |
| `RATE_LIMIT_PER_MINUTE` | No | 60 | What-ifs per minute and client address |
| `MAX_CONCURRENT_REQUESTS` | No | 16 | Requests at once per worker, before a 503 `busy` |
| `DB_POOL_TIMEOUT_SECONDS` | No | 2 | Wait for a database connection, before a 503 `busy` |
| `LOG_LEVEL` | No | `INFO` | |

`NEXT_PUBLIC_API_BASE_URL` belongs to the UI and is a **build argument**, not a runtime variable. Next.js writes it into the browser code, so a new API address means a new UI image. It must include `/v1`.

### `CORS_ORIGINS`

Write a JSON list, also for one origin: `["https://fees.example.com"]`. A comma-separated list does not start the API. Each entry is exactly what the browser sends: scheme, host and, if it isn't the usual one, the port, in lower case and without a slash at the end. The API refuses to start with `*`, a wildcard subdomain or a path (`test_an_unusable_or_wildcard_cors_origin_stops_the_start`).

### `FORWARDED_ALLOW_IPS`

Set it to the address or network that the proxy connects from, for example `10.0.0.2` or `10.0.0.0/8`, separated by commas if there are several. `*` trusts the header from everyone and takes its first entry, which the caller writes, so anyone could get a new limit with each request. It is unsafe even behind a proxy that appends to the header: use it only if nothing but the proxy can reach the API and the proxy replaces the header.

`test_forwarded_for_is_believed_only_from_a_trusted_proxy` pins this: a forged header is ignored, and behind a trusted proxy each client has its own limit.

## First deployment

Steps 2 and 3 need a computer with the project set up and `make pipeline` and `make calibrate` done ([Quick start](../README.md#quick-start)). Set `DATABASE_URL` to the hosted database in that shell first. Don't use `make db`: it starts the local containers.

1. **Build the images.**

   ```bash
   docker build -f Dockerfile.api -t fff-api .
   docker build --build-arg NEXT_PUBLIC_API_BASE_URL=https://api.example.com/v1 -t fff-frontend frontend
   ```

2. **Create the schema and load the data.** Leave `ARTIFACTS_DIR` at its default, because `make register` stores the relative path `artifacts/v1.0.0/model.ubj`, which the container reads from `/app`.

   ```bash
   make migrate
   make load-db
   make register
   ```

3. **Fill the volume.** The API needs `model.ubj` and `features.json` in `artifacts/v1.0.0/`. The image never contains the model, and Git doesn't hold `model.ubj`, so copy it from the same computer. It must come from the same run as the registered version.

4. **Start the API** with the variables above and the volume mounted read-only.

   ```bash
   docker run -d -p 127.0.0.1:8000:8000 --env-file hosted.env \
     -v /srv/fff/artifacts:/app/artifacts:ro fff-api
   ```

5. **Start the UI** on port 3000 and point the proxy at both containers. Port 8000 must not be reachable from outside except through the proxy.

## Check it

- `GET /v1/health` answers 200 with `"status": "ok"`. `degraded` means that Redis is missing. A 503 lists the reasons in `problems`.
- The UI's search and one valuation work in a browser, with no CORS error in its console.
- The limit counts each caller, not the proxy. With Redis up and default limits, send 61 what-ifs within one clock minute from one connection: the last one is 429. A phone on another network still gets 200. If it also gets 429, `FORWARDED_ALLOW_IPS` is wrong.

Use `/v1/health` to decide whether to send traffic, not to restart the container. It also answers 503 when the database is away, which a restart doesn't solve.

## Later

- **New model or data:** `make calibrate`, copy the artifacts, then `make load-db` and `make register`. The API picks it up within a minute. Until all of it matches, valuations are refused with 503.
- **New code:** run `make migrate` before the new image starts if `migrations/` changed.
- **Growth:** the API adds a row to `predictions_log` for each valuation it answers, without the client's address, and nothing deletes old rows. The other tables can be loaded again, so this is the only table that a backup protects.
- **Keep the database private.** Its feature rows are partly derived from `salimt/football-datasets`, which has no license ([data and licensing](methodology.md#data-and-licensing)).
- **No accounts.** Anyone who can reach the API can use it, including `/docs`.
