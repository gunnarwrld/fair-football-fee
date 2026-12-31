# Methodology

How the model is built and evaluated. The numbers come from [the v1.0.0 model card](../reports/model_card_v1.0.0.md), which `make calibrate` generates; the reasons behind each decision are in [PROJECT_LOG.md](PROJECT_LOG.md).

## Target

The target is `ln((value + 1) / (M + 1))`. `value` is the Transfermarkt market value, and `M` is the trailing-365-day median value of the same population, computed point-in-time. Predictions are converted back with the same `M`, so the model learns value relative to the league and doesn't have to extrapolate inflation.

The target is a crowd-sourced valuation, not a transfer fee. The main model has no contract feature, because contract dates can't be rebuilt point-in-time from open data, and it has no lagged value.

## Population

Premier League snapshots with at least 450 tracked minutes in the prior 365 days and a club confirmed by match data. This scope handles a 2023 break in source coverage and keeps training, evaluation and serving on the same population. Liga Pro Ecuador was evaluated and dropped; the evidence is in [phase2_1_population_findings.md](phase2_1_population_findings.md).

Rows: train 8,401 · val_tune 1,118 · val_calib 1,101 · test 1,288.

## Point-in-time features

Every feature uses source rows dated strictly before *t*, and ongoing injuries are clipped at *t*. `tests/test_leakage.py` checks truncation invariance (removing future rows changes nothing) and train/serve parity. The synthetic-edge-case test runs in CI; the tests on real snapshots need the local data.

## Splits and protocol

- Whole July–June cycles: train < 2023-07-01 ≤ val_tune < 2024-07-01 ≤ val_calib < 2025-07-01 ≤ test.
- Hyperparameters: Optuna with expanding-window cross-validation inside train. Model choice on val_tune. The final model is fit on train + val_tune.
- Intervals are calibrated on val_calib. The test season is scored once per model version.
- Recentering and the interval method were chosen on a rolling backtest inside train and val_tune.

## Results on the 2025/26 test season (1,288 valuations)

| Model | MdAPE | Within ±25% | log-RMSE | R² (log) | MAE | Mean log bias |
|---|---|---|---|---|---|---|
| v1.0.0 + recentering (served) | 26.6% | 47.5% | 0.472 | 0.749 | €8.77M | -0.062 |
| v1.0.0 without recentering | 33.4% | 39.9% | 0.518 | 0.698 | €10.97M | -0.218 |
| Best baseline (ridge) | 35.1% | 37.4% | 0.534 | 0.679 | €11.94M | -0.232 |

XGBoost and Ridge are statistically tied on point accuracy. XGBoost ships for native missing-value handling, interactions and exact TreeSHAP. Most of the gain over the baseline comes from recentering, which would apply to any model.

## Recentering

Each Transfermarkt revaluation round can move the whole league. The served estimate adds an offset taken from the latest completed update round, using only rounds that ended before the prediction's own round began. A sudden new shift is therefore absorbed one round later. The offset must be recomputed with `make calibrate` after every data refresh, and registration refuses a stale one.

## Prediction intervals

Mondrian split-conformal intervals, with one quantile per quartile of the model's predicted ratio, calibrated on val_calib.

- 80% interval coverage: 77.0% (95% CI 73.7%–80.1%); median width ×/÷ 1.61.
- 90% interval coverage: 88.1% (95% CI 85.6%–90.3%); median width ×/÷ 1.94.

Conformal guarantees assume that calibration and test rows are exchangeable, and later seasons drift. Coverage per batch and per bin is in [the Phase 4 report](../reports/phase4_explain_intervals.md). Players who end up valued under €5M are covered least (53.0%).

## Explanations

Exact TreeSHAP per prediction, shown as multiplicative effects vs a typical player. Age and age² are grouped, and the recentering offset is shown as its own line. The baseline, the top drivers, the other features and the adjustment multiply back exactly to the estimate.

## Known weak spots

- Players aged 32+ are over-valued: MdAPE 62.3% and mean log bias -0.515 (Phase 3, before recentering).
- Players in the under-€5M bucket (by actual value) have MdAPE 131.4% (Phase 3).
- Club data in older seasons is noisy. Rows whose club can't be confirmed by match data are excluded (about 8% of train).

## Data and licensing

Raw data is not committed. `make pipeline` does not download it: `src/data/ingest.py` checks every file listed in `PINNED_SOURCES` (`src/data/pit_sql.py`) under `data/raw/sources/` against its SHA-256 and size, and stops if one is missing or differs. Download each pinned URL to `data/raw/sources/<key>`, for example `data/raw/sources/dcaribou/games.csv.gz`. Ingestion then writes `data/raw/MANIFEST.json`, which sets the `data_version`.

- `dcaribou/transfermarkt-datasets` (CC0-1.0): competitions, clubs, players, player valuations, appearances, games, transfers.
- `salimt/football-datasets` (no license file, so all rights reserved): player profiles, market values, injuries, team competition seasons, player performances. Its raw and derived files stay gitignored, and the API never returns raw injury records. By default the API also withholds per-player injury totals and injury-named drivers (`EXPOSE_INJURY_DETAILS` is false). The model still uses aggregated injury features. Licence and GDPR questions for this source remain open.

The pinned files live on third-party hosts. If a host moves or removes one, the pipeline cannot run until a new pin is reviewed. Sources, hashes and license notes: [data_audit_report.md](data_audit_report.md).

## Reports

- [Phase 3 evaluation](../reports/phase3_evaluation.md): baselines, tuned XGBoost, error slices, secondary experiments.
- [Phase 4 explanations and intervals](../reports/phase4_explain_intervals.md): TreeSHAP, recentering, conformal coverage.
- [Model card v1.0.0](../reports/model_card_v1.0.0.md): intended use, data, performance, limitations.
- [Phase 7 load test](../reports/phase7_load_test.md): latency with and without Redis.
- [Phase 0 plan](phase0_architecture_and_data_plan.md): the original architecture and data plan.
