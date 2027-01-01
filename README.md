# Fair Football Fee

Fair Football Fee estimates a Premier League player's market value at a date *t* from playing record, injury burden and club context, using only data dated before *t*, and shows each estimate with a prediction interval, its drivers and what-if scenarios. The target, `market_value_eur`, is **Transfermarkt's crowd-sourced valuation, not a negotiated transfer fee**. It is a portfolio example of point-in-time features, honest evaluation and a model served behind a cached API.

<p align="center">
  <img src="docs/img/player.png" width="820" alt="A player's valuation page: the model's estimate next to the Transfermarkt value, the 80% and 90% prediction intervals, and the drivers behind the estimate">
</p>

**Python · XGBoost · FastAPI · Redis · PostgreSQL · Next.js · Docker**

[![CI](https://github.com/gunnarwrld/fair-football-fee/actions/workflows/ci.yml/badge.svg)](https://github.com/gunnarwrld/fair-football-fee/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Status:** v1.0.0. The pipeline, model, intervals, API, UI, Docker images and load test are built and run locally. There is no hosted demo, and a fresh clone needs the raw source files placed by hand (see Quick start).

## Highlights

- **No feature sees the future.** Features use only source rows dated before *t*; ongoing injuries are clipped at *t*. `test_truncation_invariance_on_synthetic_edge_cases` runs in CI; the real-snapshot and train/serve parity tests in `tests/test_leakage.py` need the local data.
- **Honest evaluation.** Splits are whole July–June seasons, tuning uses cross-validation inside the training years, and the 2025/26 test season (1,288 valuations) is scored once per model version. The served estimate's median absolute percentage error is 26.6%, against 35.1% for the best baseline (Ridge). Most of that gap is the recentering on Transfermarkt's latest update round, which would apply to any model: the model alone scores 33.4%, statistically tied with Ridge. `test_saved_model_reproduces_reported_test_metrics` checks these numbers (local data). See the [model card](reports/model_card_v1.0.0.md) and [methodology](docs/methodology.md).
- **Calibrated uncertainty.** Split-conformal intervals, one per quartile of predicted value, are calibrated on a held-out season. The 80% interval covered 77.0% of test valuations (95% CI 73.7%–80.1%). `test_split_conformal_reaches_nominal_coverage_on_exchangeable_data` covers the method. Infinite or missing interval bounds are refused at calibration, registration and load.
- **Explanations that add up.** Exact TreeSHAP effects vs a typical player multiply back to the estimate. `test_drivers_multiply_back_to_the_estimate` covers this.
- **Consistent what-if scenarios.** Five inputs stay inside the training range; untouched counts keep their per-minute rate, and every dependent feature is recomputed with the pipeline's formulas. `test_minutes_alone_keep_every_per_minute_rate_and_shift_the_24_month_window` covers this.

<p align="center">
  <img src="docs/img/whatif.png" width="820" alt="The what-if panel for a squad player given about 1,000 more minutes: untouched counts keep their per-minute rate, every dependent feature is recomputed, and the estimate rises 31.5%">
</p>

- **Slows down instead of failing.** A Redis error gives an uncached answer (`X-Cache: BYPASS`); past 16 concurrent requests per worker or 2 s waiting for a database connection, the API answers 503 `busy` with `Retry-After` at once. `test_dead_redis_bypasses_and_the_breaker_stops_trying_until_retry` and `test_past_the_concurrency_limit_requests_get_an_immediate_503` cover this. In the latest [load test](reports/phase7_load_test.md) on a laptop, cached valuations had a p95 of 48.0 ms at 200 requests/s; with Redis stopped, the API served 78 of 260 requests/s, refused the rest with 503 and returned no errors.
- **Contracts checked in CI.** The OpenAPI schema is committed and the UI's TypeScript types are generated from it; CI fails if either drifts (`test_committed_openapi_contract_matches_the_app`), if migrations stop matching the models, or if the images stop building.

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline: make pipeline, train, calibrate"]
        src["Pinned open datasets<br/>valuations, matches, injuries"] --> lake["DuckDB and Parquet<br/>point-in-time features"]
        lake --> train["XGBoost<br/>Optuna CV inside train"]
        train --> cal["TreeSHAP, conformal intervals,<br/>update-round recentering"]
    end
    cal -- "make register" --> pg[("Postgres<br/>serving features, model registry,<br/>predictions log")]
    lake -- "make db" --> pg
    subgraph serving["Serving: make up"]
        browser(["Browser"]) -- "pages" --> ui["Next.js<br/>static shells"]
        browser -- "JSON (CORS)" --> api["FastAPI"]
        api <-->|"cache-aside, rate limit"| redis[("Redis")]
        api --> pg
    end
```

- **The model is data, not code.** The API reads the active version from `model_versions` every 60 s and loads it from the read-only `artifacts/` mount, so a new model needs no new image.
- **The browser calls the API directly,** because search and what-if limits are per client IP. Each IP gets 120 searches (`SEARCH_RATE_LIMIT_PER_MINUTE`) and 60 what-ifs (`RATE_LIMIT_PER_MINUTE`) per clock minute by default. Set either to zero or less to disable it. A burst across a minute boundary can use twice the limit. Without Redis each worker counts separately, so the ceiling per minute is the limit times the number of workers. Behind a reverse proxy, set `FORWARDED_ALLOW_IPS` ([hosting runbook](docs/hosting.md)).

Endpoints, caching and load shedding: [serving](docs/serving.md). Reasons for each choice: [`docs/PROJECT_LOG.md`](docs/PROJECT_LOG.md).

## Quick start

You need Python 3.12, Docker, Node 22.12+ or 24 (CI uses 24) and, on macOS, `brew install libomp`. The commands assume macOS or Linux; `make doctor` checks the native libraries and Docker.

`make pipeline` downloads nothing: it checks each file in `data/raw/sources/` against the SHA-256 pins in `PINNED_SOURCES` (`src/data/pit_sql.py`) and stops if one is missing. Download each pinned URL to `data/raw/sources/<key>` first ([data sources](docs/methodology.md#data-and-licensing)).

```bash
python3.12 -m venv .venv && .venv/bin/pip install -c constraints.txt -e ".[ml,dev]"
npm --prefix frontend ci
make pipeline    # verify pinned sources → clean → point-in-time features
make train       # Phase 3 model (reuses the committed tuning.json)
make calibrate   # Phase 4 intervals, recentering, report + model card
make db          # Postgres (host port 5433) + Redis in Docker, migrations, serving tables
make register    # mark the model active in model_versions
make api         # http://localhost:8000/docs
make web         # the UI on http://localhost:3000
```

After `make db` and `make register`, `make up` runs the API and UI as containers on the same ports; `make down` stops them. `make loadtest` takes about 4 minutes and rewrites the load test report. After a data refresh or retrain, run `make calibrate`, then `make register`.

## Tests and CI

GitHub Actions runs four jobs on every push to `main` and every pull request:

| Job | What it checks |
|---|---|
| Python | `make lint` (ruff), Alembic migrations on an empty Postgres plus `alembic check`, `make test-unit`, and the database-backed tests against a seeded fixture player (`make seed-ci-db test-db`) |
| API contract | `make api-types` regenerates `frontend/openapi.json` and the TypeScript types, which must match the committed ones |
| Frontend | `make web-check`: type-check, lint, vitest, production build |
| Docker | both images build; the API image loads XGBoost and starts without a database, reporting it instead of crashing |

`tests/` holds 118 pytest test functions (counted from `def test_`). The 17 marked `data` need the local data lakehouse: they skip on a clean clone and run locally with `make test`. The other 101 run in CI, including the 5 marked `db`; locally those use the database from `make db`. The frontend has 18 vitest tests. CI and the API image install the versions pinned in `constraints.txt`.

## Limits

- **Not a transfer fee.** Fees depend on release clauses, add-ons, contract length and negotiating leverage, none of which the model sees.
- **Narrow scope.** Premier League players with at least 450 tracked minutes in the prior 12 months and a club confirmed by match data ([findings](docs/phase2_1_population_findings.md)).
- **Weak spots** ([model card](reports/model_card_v1.0.0.md)): players aged 32+ are over-valued (MdAPE 62.3% before recentering); players under €5M have MdAPE 131.4%, and the 80% interval covers 53.0% of them.
- **Outside data hosts.** The pinned files come from third-party hosts that may remove them. `salimt/football-datasets` has no license, so its files are never committed.
- **Injury details hidden by default.** Per-player injury totals and injury-named drivers are not published unless `EXPOSE_INJURY_DETAILS=true`. The model still uses injury history as an input. Whether the totals may be published at all (GDPR, and the source has no license) is an open question ([methodology](docs/methodology.md#data-and-licensing)).
- **Local only.** No hosted demo (the [hosting runbook](docs/hosting.md) has not been tried on a live host) and no authentication; what-ifs are limited to 60 a minute per client IP.
- **Machine-dependent load numbers.** They come from one laptop run and vary.

## License

Code: MIT, see [LICENSE](LICENSE). Data keeps its own licenses: `dcaribou/transfermarkt-datasets` is CC0-1.0; `salimt/football-datasets` has no license file, so all rights are reserved ([data audit](docs/data_audit_report.md)).
