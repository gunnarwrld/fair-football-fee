"""Candidate features evaluated with train-only expanding-window CV (reproducible record).

Phase 3 saw an end-of-season over-prediction on test. Two point-in-time candidates were
tested to explain it, and the decision rule is train-internal CV, never the test split:
  - `days_into_season`: days since 1 July of the valuation's season.
  - `index_growth_365d`: ln(index_t) - ln(index_{t-365}), the speed of market inflation.

v1.1 age experiment (T02): Phase 3/4 also showed persistent over-valuation for players
aged 29+. This module evaluates point-in-time age × minutes interactions and a post-peak
monotone-decreasing age constraint strictly on train-only expanding-window CV:

    python -m src.ml.experiments [--tuning artifacts/v1.0.0/tuning.json] [--output ...]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.engineer import MAIN_MODEL_FEATURES
from src.ml.data import TARGET, category_levels, feature_frame, load_population, split
from src.ml.metrics import AGE_BANDS, band
from src.ml.models import make_xgb
from src.ml.tuning import expanding_window_folds

CANDIDATE_CV_CYCLES: tuple[str, ...] = (
    "2017/2018",
    "2018/2019",
    "2019/2020",
    "2020/2021",
    "2021/2022",
    "2022/2023",
)
POST_PEAK_AGE: float = 28.0
AGE_29_PLUS_THRESHOLD: float = 29.0
UNCONSTRAINED_AGE_FEATURES: tuple[str, ...] = ("age_at_valuation", "age_squared")


def add_candidate_features(pop: pd.DataFrame) -> pd.DataFrame:
    out = pop.copy()
    dt = pd.to_datetime(out["as_of_date"]).astype("datetime64[ns]")
    season_start = pd.to_datetime((dt.dt.year - (dt.dt.month < 7).astype(int)).astype(str) + "-07-01")
    out["days_into_season"] = (dt - season_start).dt.days.astype(float)

    index = (
        pd.DataFrame({"dt": dt, "index": out["trailing_league_median_eur"].to_numpy()})
        .drop_duplicates("dt").sort_values("dt")
    )
    lookup = pd.DataFrame({"dt_prev": (dt - pd.Timedelta(days=365)).astype("datetime64[ns]"), "row": np.arange(len(out))})
    prev = pd.merge_asof(
        lookup.sort_values("dt_prev"), index.rename(columns={"dt": "dt_idx", "index": "index_prev"}),
        left_on="dt_prev", right_on="dt_idx", direction="backward",
    ).sort_values("row")
    out["index_growth_365d"] = np.log1p(out["trailing_league_median_eur"].to_numpy()) - np.log1p(prev["index_prev"].to_numpy())
    return out


def candidate_feature_cv(train: pd.DataFrame, params: dict[str, Any], levels: dict[str, list[str]]) -> dict[str, Any]:
    """Mean out-of-time RMSE and bias on the target scale for main vs main + each candidate."""
    train = add_candidate_features(train).reset_index(drop=True)
    folds = expanding_window_folds(train["cycle"], CANDIDATE_CV_CYCLES)
    y = train[TARGET].to_numpy()
    results: dict[str, Any] = {}
    for label, extra in (("main", []), ("main + days_into_season", ["days_into_season"]),
                         ("main + index_growth_365d", ["index_growth_365d"])):
        X = feature_frame(train, MAIN_MODEL_FEATURES + extra, levels)
        rmse, bias = [], []
        for tr, va in folds:
            pred = make_xgb(params).fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
            rmse.append(float(np.sqrt(np.mean((y[va] - pred) ** 2))))
            bias.append(float(np.mean(y[va] - pred)))
        results[label] = {"mean_rmse": float(np.mean(rmse)), "mean_bias": float(np.mean(bias)), "fold_rmse": rmse, "fold_bias": bias}
    results["folds"] = list(CANDIDATE_CV_CYCLES)
    return results


def add_age_experiment_features(
    pop: pd.DataFrame, peak_age: float = POST_PEAK_AGE
) -> pd.DataFrame:
    """Add point-in-time age × minutes and piecewise post-peak age features.

    All derived columns depend only on `age_at_valuation` and `mins_last_12m` (both strictly
    `< as_of_date`), preserving truncation invariance and train/serve parity.
    """
    out = pop.copy()
    age = out["age_at_valuation"].to_numpy(dtype=float)
    mins = out["mins_last_12m"].to_numpy(dtype=float)
    age_to_peak = np.minimum(age, peak_age)
    age_over_peak = np.maximum(0.0, age - peak_age)

    out["age_x_mins_12m"] = age * mins
    out["age_to_peak"] = age_to_peak
    out["age_over_peak"] = age_over_peak
    out["age_over_peak_x_mins_12m"] = age_over_peak * mins
    return out


def monotone_constraints_tuple(features: list[str], constraints: dict[str, int]) -> tuple[int, ...]:
    """Build an XGBoost `monotone_constraints` tuple aligned to `features`."""
    unknown = set(constraints) - set(features)
    if unknown:
        raise ValueError(f"Monotone constraints reference unknown features: {sorted(unknown)}")
    invalid = {k: v for k, v in constraints.items() if v not in (-1, 0, 1)}
    if invalid:
        raise ValueError(f"Monotone constraint values must be in {{-1, 0, 1}}, got: {invalid}")
    return tuple(constraints.get(feat, 0) for feat in features)


def age_experiment_specs(
    base_features: list[str] | None = None,
) -> dict[str, tuple[list[str], dict[str, int]]]:
    """Candidate feature/constraint arms for the v1.1 29+ over-valuation experiment.

    For post-peak monotone arms, `age_at_valuation` and `age_squared` are replaced by the
    hinge pair (`age_to_peak`, `age_over_peak`) so trees cannot bypass the `-1` post-peak
    constraint by splitting positively on unconstrained age features above `peak_age`.
    """
    base = list(MAIN_MODEL_FEATURES if base_features is None else base_features)
    without_unconstrained_age = [f for f in base if f not in UNCONSTRAINED_AGE_FEATURES]
    post_peak_base = ["age_to_peak", "age_over_peak", *without_unconstrained_age]
    return {
        "main": (base, {}),
        "main + age_x_mins_12m": ([*base, "age_x_mins_12m"], {}),
        "post_peak_monotone": (post_peak_base, {"age_over_peak": -1}),
        "post_peak_monotone + age_over_peak_x_mins_12m": (
            [*post_peak_base, "age_over_peak_x_mins_12m"],
            {"age_over_peak": -1, "age_over_peak_x_mins_12m": -1},
        ),
    }


def _slice_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    if len(y_true) == 0:
        return {"n": 0, "rmse": float("nan"), "bias": float("nan")}
    resid = y_true - y_pred
    return {
        "n": int(len(y_true)),
        "rmse": float(np.sqrt(np.mean(resid**2))),
        "bias": float(np.mean(resid)),
    }


def age_experiment_cv(
    train: pd.DataFrame,
    params: dict[str, Any],
    levels: dict[str, list[str]],
    *,
    peak_age: float = POST_PEAK_AGE,
    validation_cycles: tuple[str, ...] = CANDIDATE_CV_CYCLES,
    base_features: list[str] | None = None,
    model_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Evaluate v1.1 age × minutes and post-peak monotone candidates on train-only CV.

    Decision rule: compare strictly on train-internal expanding-window folds (never `val_tune`,
    `val_calib`, or `test`). Reports overall target-scale RMSE/bias, 29+ RMSE/bias, and pooled
    out-of-fold metrics by `AGE_BANDS`.
    """
    if "split" in train.columns and not (train["split"] == "train").all():
        bad = sorted(train.loc[train["split"] != "train", "split"].astype(str).unique().tolist())
        raise ValueError(f"age_experiment_cv must run on train rows only; found splits: {bad}")

    df = add_age_experiment_features(train, peak_age=peak_age).reset_index(drop=True)
    folds = expanding_window_folds(df["cycle"], validation_cycles)
    if not folds:
        raise ValueError(f"No valid expanding-window folds found for cycles {validation_cycles}")

    y = df[TARGET].to_numpy(dtype=float)
    ages = df["age_at_valuation"].to_numpy(dtype=float)
    factory = make_xgb if model_factory is None else model_factory
    specs = age_experiment_specs(base_features)

    arms: dict[str, Any] = {}
    for label, (features, constraints) in specs.items():
        X = feature_frame(df, features, levels)
        overrides: dict[str, Any] = {}
        if constraints:
            overrides["monotone_constraints"] = monotone_constraints_tuple(features, constraints)

        fold_rmse: list[float] = []
        fold_bias: list[float] = []
        fold_29_rmse: list[float] = []
        fold_29_bias: list[float] = []
        oof_y: list[np.ndarray] = []
        oof_pred: list[np.ndarray] = []
        oof_age: list[np.ndarray] = []

        for tr, va in folds:
            model = factory(params, **overrides)
            pred = np.asarray(model.fit(X.iloc[tr], y[tr]).predict(X.iloc[va]), dtype=float)
            resid = y[va] - pred
            fold_rmse.append(float(np.sqrt(np.mean(resid**2))))
            fold_bias.append(float(np.mean(resid)))

            mask_29 = ages[va] >= AGE_29_PLUS_THRESHOLD
            if np.any(mask_29):
                resid_29 = resid[mask_29]
                fold_29_rmse.append(float(np.sqrt(np.mean(resid_29**2))))
                fold_29_bias.append(float(np.mean(resid_29)))

            oof_y.append(y[va])
            oof_pred.append(pred)
            oof_age.append(ages[va])

        all_y = np.concatenate(oof_y)
        all_pred = np.concatenate(oof_pred)
        all_age = np.concatenate(oof_age)
        age_bands = band(all_age, AGE_BANDS)
        by_age_band = {
            b_label: _slice_summary(
                all_y[(age_bands == b_label).to_numpy()],
                all_pred[(age_bands == b_label).to_numpy()],
            )
            for b_label, _, _ in AGE_BANDS
        }
        mask_29_all = all_age >= AGE_29_PLUS_THRESHOLD

        arms[label] = {
            "features": features,
            "monotone_constraints": constraints,
            "mean_rmse": float(np.mean(fold_rmse)),
            "mean_bias": float(np.mean(fold_bias)),
            "fold_rmse": fold_rmse,
            "fold_bias": fold_bias,
            "age_29_plus": {
                "n_rows": int(mask_29_all.sum()),
                "mean_rmse": float(np.mean(fold_29_rmse)) if fold_29_rmse else float("nan"),
                "mean_bias": float(np.mean(fold_29_bias)) if fold_29_bias else float("nan"),
                "fold_rmse": fold_29_rmse,
                "fold_bias": fold_29_bias,
                "pooled": _slice_summary(all_y[mask_29_all], all_pred[mask_29_all]),
            },
            "by_age_band": by_age_band,
        }

    base_arm = arms["main"]
    comparisons: dict[str, Any] = {}
    for label, arm in arms.items():
        if label == "main":
            continue
        delta_rmse = arm["mean_rmse"] - base_arm["mean_rmse"]
        delta_29_rmse = arm["age_29_plus"]["mean_rmse"] - base_arm["age_29_plus"]["mean_rmse"]
        delta_29_abs_bias = abs(arm["age_29_plus"]["mean_bias"]) - abs(
            base_arm["age_29_plus"]["mean_bias"]
        )
        comparisons[label] = {
            "delta_mean_rmse": float(delta_rmse),
            "delta_age_29_plus_rmse": float(delta_29_rmse),
            "delta_age_29_plus_abs_bias": float(delta_29_abs_bias),
            "improves_overall_and_29_plus": bool(delta_rmse < 0 and delta_29_rmse < 0),
        }

    return {
        "peak_age": peak_age,
        "folds": list(validation_cycles),
        "arms": arms,
        "vs_main": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v1.1 age experiment on train-only CV.")
    parser.add_argument(
        "--tuning",
        type=Path,
        default=Path("artifacts/v1.0.0/tuning.json"),
        help="Path to tuning.json with XGBoost hyperparameters",
    )
    parser.add_argument(
        "--peak-age",
        type=float,
        default=POST_PEAK_AGE,
        help="Age threshold above which monotone-decreasing constraint applies",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON results",
    )
    args = parser.parse_args()

    pop = load_population()
    train = split(pop, "train")
    levels = category_levels(train)
    tuning = json.loads(args.tuning.read_text(encoding="utf-8"))
    results = age_experiment_cv(train, tuning["params"], levels, peak_age=args.peak_age)
    rendered = json.dumps(results, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
