---
updated: 2026-12-02T13:57:00+01:00
last_run: { task: T02, result: partial }
blocked: false
blocker: ""
next: T02
---
## Last run
- Implemented the train-only expanding-window CV harness for the v1.1 29+ over-valuation experiment in `src/ml/experiments.py` (`add_age_experiment_features`, `monotone_constraints_tuple`, `age_experiment_specs`, `age_experiment_cv`, and CLI `python -m src.ml.experiments`) comparing `main`, `main + age_x_mins_12m`, `post_peak_monotone` (piecewise `age_to_peak`/`age_over_peak` with `-1` constraint), and `post_peak_monotone + age_over_peak_x_mins_12m`.
- Added 4 unit tests in `tests/test_phase3_ml.py` covering feature derivation, monotone constraint alignment/validation, replacement of unconstrained age columns in monotone arms, and train-only enforcement + 29+ slice reporting.
- Verified syntax (`python3 -m py_compile`) and ran offline Python verification of all 4 new test scenarios (passed); `pytest`, `ruff`, and the empirical CV run on `data/features/valuation_snapshots.parquet` could not run offline because `.venv` (xgboost/scikit-learn/duckdb/pytest/ruff) and gitignored lakehouse Parquets are absent in this clean worktree.
- Updated `PLAN.md` (`T02` -> `partial`) and `STATUS.md`.
## Notes for next run
- To finish `T02`, run `make pipeline` (if lakehouse Parquets are missing) in a Python 3.12 `.venv` (`-c constraints.txt -e ".[ml,dev]"`), execute `.venv/bin/python -m src.ml.experiments --output artifacts/v1.0.0/age_experiment_cv.json`, record the train-only CV decision in `docs/PROJECT_LOG.md`, and run `make test-unit && make lint`.
- Do not touch `val_tune`, `val_calib`, or `test` when deciding whether to promote an age candidate to v1.1.
