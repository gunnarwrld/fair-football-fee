"""Split-conformal prediction intervals and update-batch recentering (Phase 4).

Score: the absolute log residual |ln(1+y) - ln(1+y_hat)|, which equals |target - predicted ratio|.
An interval is therefore symmetric in log space and multiplicative in EUR:
(1 + value) in [(1 + y_hat) * exp(-q), (1 + y_hat) * exp(q)].

Mondrian variant: calibration rows are grouped by the model's own predicted ratio (quantile bins
fitted on the calibration set) and each bin gets its own quantile, so low- and high-value
predictions each get their nominal coverage instead of only the average.

Recentering: Transfermarkt revalues the league in update rounds ("batches"), and each round can
shift every player at once (Phase 3). A batch is a run of valuation dates with no gap longer than
`BATCH_GAP_DAYS`. A prediction may be shifted by the median residual of the most recent batch
that ended before the prediction's own batch began and has at least `MIN_BATCH_ROWS`
out-of-sample rows. Every row it reads is dated strictly before the prediction.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

BATCH_GAP_DAYS = 14
MIN_BATCH_ROWS = 50
LEVELS: tuple[float, ...] = (0.8, 0.9)
DISPLAY_LEVEL = 0.8
N_BINS = 4


def batch_table(dates: Iterable[Any]) -> pd.DataFrame:
    """One row per update batch: `batch`, `start`, `end`, `n` (rows dated inside it)."""
    d = pd.to_datetime(pd.Series(list(dates))).dropna()
    counts = d.value_counts().sort_index()
    gaps = counts.index.to_series().diff().dt.days.fillna(np.inf).to_numpy()
    ids = np.cumsum(gaps > BATCH_GAP_DAYS) - 1
    frame = pd.DataFrame({"date": counts.index, "n": counts.to_numpy(), "batch": ids})
    return (
        frame.groupby("batch")
        .agg(start=("date", "min"), end=("date", "max"), n=("n", "sum"))
        .reset_index()
    )


def batch_of(dates: Iterable[Any], table: pd.DataFrame) -> np.ndarray:
    """Batch id for each date, or -1 when the date lies outside every batch."""
    d = pd.to_datetime(pd.Series(list(dates))).to_numpy()
    starts, ends = table["start"].to_numpy(), table["end"].to_numpy()
    pos = np.searchsorted(starts, d, side="right") - 1
    inside = (pos >= 0) & (d <= ends[np.clip(pos, 0, None)])
    return np.where(inside, table["batch"].to_numpy()[np.clip(pos, 0, None)], -1)


def batch_offsets(
    query_dates: Iterable[Any],
    table: pd.DataFrame,
    ref_dates: Iterable[Any],
    ref_residuals: np.ndarray,
    min_rows: int = MIN_BATCH_ROWS,
) -> tuple[np.ndarray, np.ndarray]:
    """Recentering offset and source batch id (-1 = none, offset 0) for each query date.

    `ref_*` must be out-of-sample residuals (rows the model never trained on). A batch qualifies
    as a source when it has at least `min_rows` of them; its offset is their median.
    """
    q = pd.to_datetime(pd.Series(list(query_dates))).to_numpy()
    ref = pd.DataFrame({
        "batch": batch_of(ref_dates, table),
        "resid": np.asarray(ref_residuals, dtype=float),
    })
    stats = ref[ref["batch"] >= 0].groupby("batch")["resid"].agg(["median", "size"])
    source = table.merge(stats, left_on="batch", right_index=True)
    source = source[source["size"] >= min_rows].sort_values("end")

    own = batch_of(q, table)
    starts = table.set_index("batch")["start"]
    cutoff = np.where(own >= 0, starts.reindex(own).to_numpy(), q)  # the prediction's batch start
    pos = np.searchsorted(source["end"].to_numpy(), cutoff, side="left") - 1  # end strictly before
    has = pos >= 0
    offsets = np.where(has, source["median"].to_numpy()[np.clip(pos, 0, None)], 0.0) if len(source) else np.zeros(len(q))
    ids = np.where(has, source["batch"].to_numpy()[np.clip(pos, 0, None)], -1) if len(source) else np.full(len(q), -1)
    return offsets.astype(float), ids.astype(int)


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """The ceil((n + 1) * level)-th smallest score (finite-sample split-conformal quantile)."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = int(np.ceil((len(s) + 1) * level))
    return float(s[k - 1]) if 1 <= k <= len(s) else float("inf")


@dataclass
class ConformalIntervals:
    """Per-bin conformal quantiles of |residual| on the predicted-ratio scale."""

    levels: list[float]
    edges: list[float]  # inner bin edges on the predicted ratio; empty = one global bin
    quantiles: dict[str, list[float]]  # str(level) -> quantile per bin
    n_calib: list[int]
    recentered: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def fit(
        cls, pred_ratio: np.ndarray, residual: np.ndarray, levels: Iterable[float] = LEVELS,
        n_bins: int = 1, recentered: bool = False,
    ) -> ConformalIntervals:
        pred = np.asarray(pred_ratio, dtype=float)
        scores = np.abs(np.asarray(residual, dtype=float))
        edges = np.quantile(pred, np.linspace(0, 1, n_bins + 1)[1:-1]).tolist() if n_bins > 1 else []
        bins = np.searchsorted(edges, pred, side="right")
        levels = [float(lv) for lv in levels]
        quantiles = {str(lv): [conformal_quantile(scores[bins == b], lv) for b in range(n_bins)] for lv in levels}
        n_calib = [int((bins == b).sum()) for b in range(n_bins)]
        fitted = cls(levels, edges, quantiles, n_calib, recentered)
        _raise_if_invalid(fitted.validate())
        return fitted

    def bins(self, pred_ratio: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.edges, np.asarray(pred_ratio, dtype=float), side="right")

    def halfwidth(self, pred_ratio: np.ndarray, level: float) -> np.ndarray:
        return np.asarray(self.quantiles[str(float(level))])[self.bins(pred_ratio)]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> list[str]:
        """Problems that would make these intervals unusable (empty list = valid).

        `conformal_quantile` still returns `inf` when the finite-sample rank exceeds `n`;
        this check is what refuses that result at fit, load and registration time.
        """
        return _interval_problems(self.levels, self.edges, self.quantiles, self.n_calib)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConformalIntervals:
        try:
            loaded = cls(**data)
        except TypeError as exc:
            raise ValueError(f"conformal intervals dict is incomplete: {exc}") from exc
        _raise_if_invalid(loaded.validate())
        return loaded

    @classmethod
    def from_serving_config(cls, data: dict[str, Any]) -> ConformalIntervals:
        """Build from `conformal.json` or `model_versions.conformal_quantiles` and refuse a bad config."""
        try:
            loaded = cls(
                levels=[float(lv) for lv in data["levels"]],
                edges=list(data["bins"]["edges"]),
                quantiles=dict(data["quantiles"]),
                n_calib=[int(n) for n in data["n_calib"]],
                recentered=bool(data.get("recentering", {}).get("enabled", False)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"conformal config is missing or malformed: {exc}") from exc
        problems = loaded.validate()
        if not loaded.levels:
            problems.append("levels is empty; at least the display level is required")
        display = _as_float(data.get("display_level"))
        if display is None:
            problems.append(f"display_level {data.get('display_level')!r} is missing or not a number")
        elif display not in loaded.levels:
            problems.append(f"display_level {display} is not one of the levels {loaded.levels}")
        _raise_if_invalid(problems)
        return loaded


def _raise_if_invalid(problems: list[str]) -> None:
    if problems:
        raise ValueError("invalid conformal intervals: " + "; ".join(problems))


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _interval_problems(
    levels: Iterable[Any], edges: Iterable[Any], quantiles: Any, n_calib: Iterable[Any],
) -> list[str]:
    """Finite quantiles, strictly ascending edges, matching bin counts, nested coverage levels."""
    problems: list[str] = []
    edge_list = list(edges)
    n_bins = len(edge_list) + 1
    n_list = list(n_calib)

    parsed_edges: list[float] = []
    for i, edge in enumerate(edge_list):
        number = _as_float(edge)
        if number is None or not np.isfinite(number):
            problems.append(f"bin edge {i} is {edge!r}; edges must be finite")
        else:
            parsed_edges.append(number)
    if len(parsed_edges) == len(edge_list):
        for i in range(len(parsed_edges) - 1):
            if not parsed_edges[i] < parsed_edges[i + 1]:
                problems.append(
                    f"bin edges must be strictly ascending, got {parsed_edges[i]} then {parsed_edges[i + 1]}"
                )

    if len(n_list) != n_bins:
        problems.append(f"n_calib has {len(n_list)} entries but there are {n_bins} bins (len(edges)+1)")

    def n_for(bin_index: int) -> str:
        if 0 <= bin_index < len(n_list):
            return str(n_list[bin_index])
        return "?"

    if not isinstance(quantiles, dict):
        problems.append(f"quantiles must be a dict keyed by level, got {type(quantiles).__name__}")
        return problems

    parsed_levels: list[float] = []
    for lv in levels:
        number = _as_float(lv)
        if number is None or not np.isfinite(number):
            problems.append(f"level {lv!r} is not a finite number")
        else:
            parsed_levels.append(number)

    by_level: dict[float, list[Any]] = {}
    for lv in parsed_levels:
        key = str(lv)
        qs = quantiles.get(key)
        if qs is None:
            problems.append(f"missing quantiles for level {lv}")
            continue
        if not isinstance(qs, list):
            problems.append(f"quantiles for level {lv} must be a list, got {type(qs).__name__}")
            continue
        if len(qs) != n_bins:
            problems.append(f"level {lv}: expected {n_bins} quantiles (one per bin), got {len(qs)}")
        by_level[lv] = qs
        for b, q in enumerate(qs):
            n_txt = n_for(b)
            if q is None:
                problems.append(f"bin {b} level {lv} n={n_txt}: missing quantile")
                continue
            number = _as_float(q)
            if number is None or not np.isfinite(number):
                problems.append(f"bin {b} level {lv} n={n_txt}: quantile is {q} (must be finite)")
            elif number < 0:
                problems.append(f"bin {b} level {lv} n={n_txt}: quantile is {q} (must be >= 0)")

    ordered = sorted(by_level)
    for lo, hi in itertools.pairwise(ordered):
        q_lo, q_hi = by_level[lo], by_level[hi]
        for b in range(min(len(q_lo), len(q_hi), n_bins)):
            lo_n, hi_n = _as_float(q_lo[b]), _as_float(q_hi[b])
            if lo_n is None or hi_n is None or not np.isfinite(lo_n) or not np.isfinite(hi_n):
                continue
            if hi_n < lo_n:
                problems.append(
                    f"bin {b} n={n_for(b)}: level {hi} quantile {q_hi[b]} is below "
                    f"level {lo} quantile {q_lo[b]}"
                )
    return problems


def coverage_by(covered: np.ndarray, groups: Iterable[Any]) -> list[dict[str, Any]]:
    """Coverage and row count per group, in group order."""
    df = pd.DataFrame({"g": list(groups), "c": np.asarray(covered, dtype=float)})
    out = df.groupby("g", sort=True)["c"].agg(["size", "mean"]).reset_index()
    return [{"group": str(r.g), "n": int(r.size), "coverage": float(r.mean)} for r in out.itertuples()]
