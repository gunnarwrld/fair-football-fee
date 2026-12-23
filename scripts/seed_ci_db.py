"""Seed a migrated Postgres with the minimum rows the `db` tests need in CI.

Registers `v1.0.0` through `src.ml.registry` (so the conformal/data-version check still runs),
then inserts one obviously fake player and a serving-feature row whose `data_version` matches
`conformal.json`. The trained `model.ubj` is gitignored, so when it is absent this writes a
tiny stand-in with the same feature list; tests that need the real player and the real model
stay marked `data` and do not run here.

It writes only to an isolated target: the database the connection actually uses must be named
`*_test` (checked with `current_database()` on the one session that does every write), and
`ARTIFACTS_DIR`, its version directory and the model file, resolved the way the writer opens them,
must lie outside the repository's `artifacts/`, so running it locally can't replace the serving
model or rows.

    ARTIFACTS_DIR=/tmp/fff-ci-artifacts DATABASE_URL=...<db>_test python scripts/seed_ci_db.py
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.data.clean import normalize_player_name
from src.db.models import Player, PlayerCurrentFeatures
from src.db.session import SessionLocal
from src.ml.data import feature_frame
from src.ml.models import load_native
from src.ml.registry import register_model

MODEL_VERSION = "v1.0.0"
# Obviously fake identifiers: not a real Transfermarkt player, not attached to real data
CI_PLAYER_ID = 999999
CI_TM_PLAYER_ID = 999999
CI_PLAYER_NAME = "CI Fixture Player"
CI_FEATURES: dict[str, Any] = {
    "position_group": "MID", "preferred_foot": "right", "age_at_valuation": 24.5, "age_squared": 600.25,
    "height_cm": 180.0, "club_tenure_days_capped": 400.0, "prior_season_appearances": 30.0,
    "prior_season_minutes": 2200.0, "prior_season_goals": 4.0, "prior_season_assists": 3.0,
    "prior_2seasons_minutes": 4000.0, "prior_season_goals_per90_shrunk": 0.12, "prior_season_assists_per90_shrunk": 0.1,
    "mins_last_12m": 2000.0, "mins_last_24m": 3600.0, "appearances_last_12m": 28.0, "appearances_last_24m": 50.0,
    "goals_last_12m": 4.0, "assists_last_12m": 3.0, "goals_per90_shrunk_12m": 0.155172, "assists_per90_shrunk_12m": 0.124138,
    "cards_per90_12m": 0.124138, "clean_sheets_per90_12m": 0.217241, "goals_conceded_per90_12m": 1.055172,
    "minutes_trend_12m_vs_prev12m": 400.0, "injury_days_12m": None, "injury_days_24m": None, "injury_count_12m": None,
    "injury_count_24m": None, "is_currently_injured_at_t": None, "days_since_last_injury_end_capped": None,
}


# Connection options that can choose a different database than the URL path names
DATABASE_OVERRIDE_OPTIONS = {"dbname", "database", "service"}


def database_name_problem(database: str) -> str | None:
    if database.endswith("_test"):
        return None
    return f"database {database!r} is not a test database (its name must end in '_test')"


def isolation_problems(database_url: str, artifacts_dir: Path) -> list[str]:
    """Reasons this target is not an isolated test database and artifact directory (empty = isolated)."""
    problems: list[str] = []
    url = make_url(database_url)
    if problem := database_name_problem(url.database or ""):
        problems.append(problem)
    overrides = sorted(name for name in url.query if name.lower() in DATABASE_OVERRIDE_OPTIONS)
    if overrides:
        problems.append(f"DATABASE_URL sets {', '.join(overrides)}, which can connect to another database than its path")
    # Resolve as the writer opens them: relative to the working directory, following symlinks
    serving_artifacts = (PROJECT_ROOT / "artifacts").resolve()
    version_dir = artifacts_dir / MODEL_VERSION
    for path in (artifacts_dir, version_dir, version_dir / "model.ubj"):
        target = path.resolve()
        if target == serving_artifacts or serving_artifacts in target.parents:
            problems.append(f"{path} resolves into the repository's artifacts/; point ARTIFACTS_DIR at a copy elsewhere")
    return problems


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_loadable_model(artifact_dir: Path) -> None:
    """Write a tiny stand-in `model.ubj` when the trained binary is not on this machine."""
    model_path = artifact_dir / "model.ubj"
    if model_path.exists():
        return
    spec = _read(artifact_dir / "features.json")
    features, levels = spec["features"], spec["categorical_levels"]
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(300):
        row = {k: (v * rng.uniform(0.5, 1.5) if isinstance(v, float) else v) for k, v in CI_FEATURES.items()}
        row["position_group"] = rng.choice(levels["position_group"])
        rows.append(row)
    X = feature_frame(pd.DataFrame(rows), features, levels)
    y = 0.0005 * (X["mins_last_12m"] - 2000) - 0.02 * (X["age_at_valuation"] - 26) ** 2 + rng.normal(0, 0.05, len(X))
    model = load_native("xgboost").XGBRegressor(
        n_estimators=40, max_depth=3, enable_categorical=True, tree_method="hist",
    ).fit(X, y)
    model.save_model(model_path)
    print(f"wrote stand-in {model_path} (trained binary not present)")


def seed_player(session: Session, data_version: str, features: dict[str, Any]) -> None:
    player = {
        "id": CI_PLAYER_ID,
        "tm_player_id": CI_TM_PLAYER_ID,
        "full_name": CI_PLAYER_NAME,
        "normalized_name": normalize_player_name(CI_PLAYER_NAME),
        "position_group": features["position_group"],
        "preferred_foot": features["preferred_foot"],
        "height_cm": int(features["height_cm"]),
        "current_club": "CI Fixture FC",
        "current_league_code": "GB1",
    }
    stmt = pg_insert(Player).values(player)
    session.execute(stmt.on_conflict_do_update(index_elements=["id"], set_={k: stmt.excluded[k] for k in player if k != "id"}))
    serving = {
        "player_id": CI_PLAYER_ID,
        "as_of_date": date(2026, 6, 3),
        "data_version": data_version,
        "league_code": "GB1",
        "trailing_league_median_eur": 25_000_000.0,
        "features": features,
    }
    feat_stmt = pg_insert(PlayerCurrentFeatures).values(serving)
    session.execute(feat_stmt.on_conflict_do_update(
        index_elements=["player_id"],
        set_={k: feat_stmt.excluded[k] for k in serving if k != "player_id"},
    ))


def main() -> None:
    problems = isolation_problems(settings.database_url, settings.artifacts_dir)
    if problems:
        raise SystemExit("refusing to seed: " + "; ".join(problems))
    artifact_dir = settings.artifacts_dir / MODEL_VERSION
    spec = _read(artifact_dir / "features.json")
    conformal = _read(artifact_dir / "conformal.json")
    missing = [name for name in spec["features"] if name not in CI_FEATURES]
    extra = [name for name in CI_FEATURES if name not in spec["features"]]
    if missing or extra:
        raise SystemExit(f"CI fixture features do not match features.json: missing={missing} extra={extra}")

    session = SessionLocal()
    try:
        # The same session (one connection, one transaction) does every write below
        if problem := database_name_problem(session.scalar(text("SELECT current_database()")) or ""):
            raise SystemExit(f"refusing to seed: on the actual connection, {problem}")
        ensure_loadable_model(artifact_dir)
        registered = register_model(MODEL_VERSION, activate=True, session=session)
        seed_player(session, conformal["data_version"], {name: CI_FEATURES[name] for name in spec["features"]})
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
    print(json.dumps({"registered": registered, "player_id": CI_PLAYER_ID, "data_version": conformal["data_version"]}))


if __name__ == "__main__":
    main()
