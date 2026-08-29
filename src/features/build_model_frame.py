"""Assemble ``model_frame`` — the table Phase 5 fits on.

Two tables, on purpose. ``prediction_points`` is the point-in-time raw material:
one row per (player, feature season), every monetary value joined as-of 1
February of T+1, nothing derived. ``model_frame`` is that table plus the features
a model actually consumes and the targets it is scored against.

Keeping them apart is not tidiness. ``prediction_points`` is the artifact whose
dating discipline every later phase depends on, and re-deriving it every time a
feature idea changes would put that discipline at risk for no reason. This module
only ever *adds* columns; it never revises a dated one.

Order of operations, and why it is that order
---------------------------------------------

1. **Season-T performance** (:mod:`src.features.performance`) — per-90 rates,
   availability, team context, the goalkeeper set. All complete before the
   prediction date.
2. **Trajectory** (:mod:`src.features.trajectory`) — lags and deltas, which need
   step 1's columns to lag. Every shift is backwards and asserts its own
   ordering.
3. **Targets** (:mod:`src.features.targets`) — deliberately last, and deliberately
   in a module of their own, so that no feature can be computed from a frame
   that has a target in it.

The one guarantee this module makes
-----------------------------------

**No target column is ever an input to a feature column.** Step 3 runs after
steps 1 and 2 and writes into a fresh frame that is merged in at the end;
``tests/test_model_frame.py`` asserts the property on the artifact rather than
trusting this paragraph.

Usage:
    python -m src.features.build_model_frame
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import pandas as pd

from src.features import performance, targets, trajectory
from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

OUTPUT = "model_frame.parquet"
SUMMARY = "_model_frame_summary.json"

# Panel columns carried through unchanged. Everything else in
# `prediction_points` is either derivation input or bookkeeping and is left
# there; the model frame is not a second copy of the panel.
CARRIED = (
    "player_id", "season", "prediction_date", "player_name", "in_population",
    "age_at_prediction_date", "age_at_league_year_end", "nationality",
    "height_cm", "primary_broad_position", "primary_general_position",
    "general_position", "first_observed_mls_season", "minutes_played",
    "team_id", "n_teams", "multi_club_season", "exclude_from_team_adjusted",
    "base_salary", "guaranteed_compensation", "salary_observed_at",
    "salary_staleness_days", "salary_season", "salary_is_for_feature_season",
    "salary_season_lag", "comp_above_max_budget_charge_estimated",
    "u22_slot_eligible_estimated", "tm_player_id", "tm_matched",
    "market_value_eur", "mv_observed_at", "mv_staleness_days",
    "prior_transfers_known", "prior_transfers_with_fee_known",
    "prior_transfers_ambiguous", "days_since_last_known_transfer",
    "comp_target_observable_t2", "comp_target_observable_t3",
    "mv_target_observable_t2", "mv_target_observable_t3",
    "horizon_reached_t2", "horizon_reached_t3",
)


# Above this absolute Pearson correlation, two features are close enough to
# being the same column that a linear model cannot separate them. Not a failure
# condition -- brief section 19 assigns the multicollinearity audit to Phase 5,
# against the assembled matrix -- but the pairs are found here so Phase 5
# inherits a list rather than a surprise.
NEAR_DUPLICATE_THRESHOLD = 0.95


def near_duplicate_pairs(frame: pd.DataFrame, columns: list[str],
                         threshold: float = NEAR_DUPLICATE_THRESHOLD) -> list[dict]:
    """Feature pairs correlating above ``threshold``, computed on the outfield rows.

    Goalkeeper rows are excluded because the two feature sets are disjoint by
    construction: every outfield column is null for a keeper, so pooling them
    would compute each correlation on whichever rows happen to have both, which
    is not a population.
    """
    outfield = frame[~frame["is_goalkeeper"].astype(bool)]
    numeric = [c for c in columns
               if not c.startswith("gk_")
               and pd.api.types.is_numeric_dtype(frame[c])]
    corr = outfield[numeric].astype(float).corr()
    pairs = []
    for i, a in enumerate(numeric):
        for b in numeric[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) >= threshold:
                pairs.append({"a": a, "b": b, "pearson_r": round(float(r), 4)})
    return sorted(pairs, key=lambda d: -abs(d["pearson_r"]))


def build(cfg: Config) -> tuple[pd.DataFrame, dict]:
    processed = cfg.path("processed")
    interim = cfg.path("interim")
    panel = pd.read_parquet(processed / "prediction_points.parquet")

    missing = [c for c in CARRIED if c not in panel.columns]
    if missing:
        raise KeyError(
            f"prediction_points is missing carried columns {missing} -- rebuild "
            f"it with `python -m src.features.panel` before this stage")

    frame = panel[list(CARRIED)].copy()

    # 1. Season-T performance.
    perf = performance.build(panel, interim)
    frame = frame.merge(perf, on=["player_id", "season"], how="left")

    # 2. Trajectory. Needs the performance columns in place to lag them, and
    #    needs the frame sorted; `trajectory.build` re-sorts and asserts.
    traj = trajectory.build(
        frame, trailing_seasons=int(cfg.require("features", "trailing_seasons")))
    frame = frame.merge(traj, on=["player_id", "season"], how="left")

    feature_columns = [c for c in frame.columns if c not in CARRIED]

    # 3. Targets, last and from the panel rather than from `frame`, so nothing
    #    a target touches can have reached a feature.
    tgt, target_summary = targets.build(cfg, panel, interim)
    frame = frame.merge(tgt, on=["player_id", "season"], how="left")

    frame = frame.sort_values(["season", "player_id"]).reset_index(drop=True)
    target_columns = [c for c in frame.columns
                      if c.startswith("target_") or c.startswith("transfer_target_")]

    pop = frame["in_population"]
    summary = {
        # Scanned over the carried columns as well as the engineered ones.
        # The first version looked only at what this module created, which is
        # why `age_at_prediction_date` ~ `age_at_league_year_end` at r = 1.000
        # survived into Phase 5's design matrix -- both are carried, so neither
        # was ever compared with the other.
        "near_duplicate_feature_pairs": near_duplicate_pairs(
            frame[pop], list(CARRIED) + feature_columns),
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "as_of_date": str(cfg.as_of_date),
        "overlay_enabled": cfg.overlay_enabled,
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "carried_columns": len(CARRIED),
        "feature_columns": len(feature_columns),
        "target_columns": len(target_columns),
        "in_population_rows": int(pop.sum()),
        "goalkeeper_rows": int(frame["is_goalkeeper"].sum()),
        "league_strength_adjustment": cfg.require("features", "league_strength_adjustment"),
        "feature_coverage_in_population": {
            c: round(float(frame.loc[pop, c].notna().mean()), 4)
            for c in feature_columns
        },
        "targets": target_summary,
    }

    out = processed / OUTPUT
    frame.to_parquet(out, index=False)
    (processed / SUMMARY).write_text(
        jsonio.dumps(summary), encoding="utf-8")
    log.info("wrote %s (%d rows, %d columns: %d carried, %d features, %d targets)",
             out, len(frame), frame.shape[1], len(CARRIED),
             len(feature_columns), len(target_columns))
    return frame, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    _, summary = build(load_config(a.config))

    for pair in summary["near_duplicate_feature_pairs"]:
        log.info("near-duplicate features r=%+.3f  %s ~ %s",
                 pair["pearson_r"], pair["a"], pair["b"])
    thin = {c: v for c, v in summary["feature_coverage_in_population"].items()
            if v < 0.50}
    if thin:
        log.info("features under 50%% coverage in the population (expected for the "
                 "goalkeeper set and the first-season lags): %d columns", len(thin))
    log.info("full per-column coverage in %s", SUMMARY)


if __name__ == "__main__":
    main()
