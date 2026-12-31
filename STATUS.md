---
updated: 2026-12-31T16:55:00+01:00
last_run: { task: T07, result: done }
blocked: false
blocker: ""
next: T02
---
## Last run
- T06 and T07: added `docs/hosting.md` and `docs/hosted.env.example`, passed `CORS_ORIGINS` through compose and made the API refuse a wildcard origin. Nothing is deployed. The `TestClient` warning is recorded in `docs/PROJECT_LOG.md`.

## Earlier run
- Created `PLAN.md` from `README.md`, `docs/PROJECT_LOG.md`, and `CLAUDE.md`, capturing completed Phases 0–7 (`v1.0.0`) and prioritized post-v1.0.0 tasks (`T02`–`T07`).
- Created `STATUS.md` in the required layout and marked `T01` as `done` in `PLAN.md`.
- Checked offline test/lint tooling (`python3 -m pytest`, `python3 -m ruff`, `.venv`, `frontend/node_modules`): no local `.venv` or `frontend/node_modules` installed in this clean worktree, so tests/linters could not run offline.
## Notes for next run
- Phases 0–7 are complete; `v1.0.0` is the active baseline. Read `CLAUDE.md` invariants before touching `src/ml/` or `src/data/` (never decide features on the 2025/26 test split).
- Before running `T02` (`v1.1` age experiment), ensure a Python 3.12 virtualenv with `-c constraints.txt -e ".[ml,dev]"` and local lakehouse data (`make pipeline`) are available.
- Keep `docs/PROJECT_LOG.md` updated with any modeling or architecture decision.
