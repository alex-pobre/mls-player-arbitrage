"""Build ``prediction_points`` — the point-in-time modelling panel.

One row per (player, feature season T), stamped with an explicit prediction
date of 1 February of T+1, carrying only information that was knowable on that
date. This is the table every later phase joins to, so the discipline has to be
enforced here rather than reasserted downstream.

Scope: assembly and point-in-time joining. **Not** feature engineering —
per-90s, trajectory deltas, team-relative metrics and the target variables
themselves belong to Phase 4. What this module produces is the raw material,
correctly dated.

Four commitments
----------------

**The population frame comes from ASA, never from match success.** Conditioning
on "we could find him in Transfermarkt" would condition on being retained in a
2026 snapshot — a future property (DISCOVERY.md 7.8). Transfermarkt match
status is carried as an observed covariate instead.

**Everything monetary is joined as-of, with its own observation date.** Salary
comes from the last MLSPA release at or before the prediction date; market
value from the last Transfermarkt batch at or before it. Both carry
``*_observed_at`` and ``*_staleness_days`` so a fresh read and a fourteen-month
carry-forward are never confused for each other.

**Transfer history is classified, not assumed.** Events whose plausible
interval straddles the prediction date are counted as ambiguous and excluded
from both the "already happened" and "still to happen" counts (see
:mod:`src.features.pit`).

**Multi-club seasons stay in the panel and are flagged.** ASA pools a
multi-club season into one row, so those performance totals cannot be
attributed to one team environment. They are excluded from *team-adjusted*
features specifically — a Phase 4 obligation this module records via
``exclude_from_team_adjusted`` — rather than dropped from the panel or
minutes-weighted across clubs. ASA does not publish the per-club minutes split,
so weighting would invent an attribution the source grain cannot support.

Usage:
    python -m src.features.panel
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd

from src.features import roster_status
from src.features.pit import (
    AMBIGUOUS, FUTURE, KNOWN,
    annotate_transfers, asof_join, classify_against_date, prediction_date,
)
from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

# Horizons at which a future outcome is checked for availability. The targets
# themselves are Phase 4; what is recorded here is only whether an observation
# exists to build one from, which the missingness analysis needs.
TARGET_HORIZONS = (2, 3)

# A target observation must fall within this many days after the horizon date
# to count as observing that horizon. Transfermarkt revalues roughly twice a
# year, so a year of tolerance admits the next scheduled batch without letting
# an arbitrarily distant valuation stand in for a missing one.
TARGET_TOLERANCE_DAYS = 365


def _completed_feature_seasons(cfg: Config) -> list[int]:
    first = int(cfg.require("seasons", "panel_first"))
    last = int(cfg.require("seasons", "panel_last"))
    completed = set(cfg.completed_seasons)
    return [s for s in range(first, last + 1) if s in completed]


# --------------------------------------------------------------------------
# spine
# --------------------------------------------------------------------------

def build_spine(cfg: Config, interim: Path) -> pd.DataFrame:
    """Player-seasons and their prediction dates, from ASA alone."""
    xg = pd.read_parquet(interim / "asa_player_xgoals.parquet")
    players = pd.read_parquet(interim / "asa_players.parquet")
    seasons = _completed_feature_seasons(cfg)
    min_minutes = int(cfg.require("entity_resolution", "population_min_minutes"))

    spine = xg[xg["season"].isin(seasons)][[
        "player_id", "season", "team_id", "team_ids", "n_teams",
        "multi_club_season", "general_position", "minutes_played",
    ]].copy()

    spine = spine.merge(
        players[["player_id", "player_name", "birth_date", "nationality",
                 "height_cm", "primary_broad_position", "primary_general_position"]],
        on="player_id", how="left",
    )

    spine["prediction_date"] = spine["season"].map(
        lambda s: prediction_date(cfg, int(s)))
    spine["age_at_prediction_date"] = roster_status.age_at(
        spine["birth_date"], spine["prediction_date"])
    spine["age_at_league_year_end"] = roster_status.age_at(
        spine["birth_date"], pd.to_datetime(spine["season"].astype(str) + "-12-31"))

    spine["in_population"] = spine["minutes_played"] >= min_minutes

    # Phase 3 decision, recorded as a column so Phase 4 cannot forget it.
    # A multi-club season keeps its row and its indicator; what it loses is
    # eligibility for team-adjusted features, because its totals are pooled
    # across clubs and ASA publishes no per-club split.
    spine["exclude_from_team_adjusted"] = (
        spine["multi_club_season"].astype(bool) | spine["team_id"].isna()
    )

    log.info("spine: %d player-seasons across %d seasons (%d in population)",
             len(spine), spine["season"].nunique(), int(spine["in_population"].sum()))
    return spine.sort_values(["player_id", "season"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# as-of joins
# --------------------------------------------------------------------------

def join_salary(cfg: Config, spine: pd.DataFrame, interim: Path) -> pd.DataFrame:
    """Attach the most recent MLSPA compensation observation at or before P.

    Joined against ``mlspa_release``, never by season key. A season-T salary
    published in September of year T is knowable at 1 February of T+1; the
    April release of T+1 is not, and joining by season would silently admit it.
    """
    sal = pd.read_parquet(interim / "asa_player_salaries.parquet").copy()
    sal = sal.rename(columns={"season": "salary_season",
                              "team_id": "salary_team_id"})
    out = asof_join(
        spine, sal,
        left_on="prediction_date", right_on="mlspa_release",
        by="player_id", suffix="salary",
        value_columns=["base_salary", "guaranteed_compensation",
                       "salary_season", "salary_team_id"],
    )
    # Whether the compensation observation describes the feature season itself
    # or an earlier one. A player absent from the final season-T release (a
    # late signing, or one who left) carries an older figure; that is a real
    # feature of what a club would have known, so it is flagged, not repaired.
    out["salary_is_for_feature_season"] = out["salary_season"] == out["season"]
    out["salary_season_lag"] = out["season"] - out["salary_season"]
    n = int(out["guaranteed_compensation"].notna().sum())
    log.info("salary as-of join: %d/%d rows carry a compensation observation (%.1f%%)",
             n, len(out), 100 * n / max(len(out), 1))
    return out


def join_market_value(cfg: Config, panel: pd.DataFrame,
                      interim: Path, processed: Path) -> pd.DataFrame:
    """Attach the most recent Transfermarkt valuation at or before P.

    Runs only when the overlay is enabled. With it disabled the columns are
    still created, all null, so downstream code has one shape to handle and the
    ASA-only tier stays a complete deliverable.
    """
    panel = panel.copy()
    empty_cols = {
        "tm_player_id": pd.NA, "tm_matched": False,
        "market_value_eur": pd.NA, "mv_observed_at": pd.NaT,
        "mv_staleness_days": pd.NA,
    }
    if not cfg.overlay_enabled:
        log.warning("overlay disabled -- market-value columns created empty")
        for c, v in empty_cols.items():
            panel[c] = v
        return panel

    idmap = pd.read_parquet(processed / "player_identity_map.parquet")
    tm = idmap[(idmap["source"] == "transfermarkt")
               & idmap["source_player_id"].notna()]
    canon_to_tm = tm.set_index("canonical_player_id")["source_player_id"]

    panel["tm_player_id"] = panel["player_id"].map(canon_to_tm)
    panel["tm_matched"] = panel["tm_player_id"].notna()

    pv = pd.read_parquet(interim / "tm_player_valuations.parquet")[
        ["player_id", "date", "market_value_in_eur"]].rename(
        columns={"player_id": "tm_player_id"})

    matched = panel[panel["tm_matched"]].copy()
    unmatched = panel[~panel["tm_matched"]].copy()

    joined = asof_join(
        matched, pv,
        left_on="prediction_date", right_on="date",
        by="tm_player_id", suffix="mv",
        value_columns=["market_value_in_eur"],
    ).rename(columns={"market_value_in_eur": "market_value_eur"})

    for c in ("market_value_eur", "mv_observed_at", "mv_staleness_days"):
        unmatched[c] = empty_cols[c] if c in empty_cols else pd.NA

    out = pd.concat([joined, unmatched], ignore_index=True)
    n = int(out["market_value_eur"].notna().sum())
    log.info("market value as-of join: %d/%d rows carry a valuation (%.1f%%); "
             "%d rows matched to Transfermarkt",
             n, len(out), 100 * n / max(len(out), 1), int(out["tm_matched"].sum()))
    return out.sort_values(["player_id", "season"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# transfer history, classified
# --------------------------------------------------------------------------

def join_transfer_history(cfg: Config, panel: pd.DataFrame, interim: Path) -> pd.DataFrame:
    """Counts of prior transfers that were *certainly* complete at P.

    Every transfer is first expanded into a plausible event interval, then
    classified against each prediction date. Only ``known`` events contribute
    to the history counts; ``ambiguous`` ones are counted separately so their
    exclusion is visible rather than implicit.
    """
    panel = panel.copy()
    cols = ["prior_transfers_known", "prior_transfers_with_fee_known",
            "prior_transfers_ambiguous", "days_since_last_known_transfer"]
    if not cfg.overlay_enabled:
        for c in cols:
            panel[c] = pd.NA
        return panel

    tr = annotate_transfers(cfg, pd.read_parquet(interim / "tm_transfers.parquet"))
    tr = tr[tr["player_id"].isin(set(panel["tm_player_id"].dropna()))]

    parts = []
    for P, block in panel.groupby("prediction_date"):
        status = classify_against_date(tr, P)
        known = tr[status.eq(KNOWN)]
        amb = tr[status.eq(AMBIGUOUS)]

        agg_known = known.groupby("player_id").agg(
            prior_transfers_known=("player_id", "size"),
            prior_transfers_with_fee_known=("transfer_fee", lambda s: int((s > 0).sum())),
            last_known_transfer=("event_latest", "max"),
        )
        agg_amb = amb.groupby("player_id").size().rename("prior_transfers_ambiguous")

        b = block.merge(agg_known, left_on="tm_player_id", right_index=True, how="left")
        b = b.merge(agg_amb, left_on="tm_player_id", right_index=True, how="left")
        b["days_since_last_known_transfer"] = (
            P - pd.to_datetime(b["last_known_transfer"])).dt.days
        parts.append(b.drop(columns=["last_known_transfer"]))

    out = pd.concat(parts, ignore_index=True)
    for c in ("prior_transfers_known", "prior_transfers_with_fee_known",
              "prior_transfers_ambiguous"):
        out[c] = out[c].fillna(0).astype("Int64")
    # Only meaningful where the player is matched at all.
    out.loc[~out["tm_matched"], cols] = pd.NA
    return out.sort_values(["player_id", "season"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# target observability (bookkeeping only -- targets are built in Phase 4)
# --------------------------------------------------------------------------

def add_target_observability(cfg: Config, panel: pd.DataFrame, interim: Path) -> pd.DataFrame:
    """Flag whether a future outcome could be *observed*, without building it.

    The missingness analysis (brief section 12) and the survivorship work
    (section 46) both need to know which prediction points have an observable
    T+2 / T+3 outcome and which do not — and non-observability is itself an
    outcome, since a player can lose valuation coverage precisely by leaving
    MLS. Recording availability here keeps that analysis honest while leaving
    target construction to Phase 4.
    """
    panel = panel.copy()
    sal = pd.read_parquet(interim / "asa_player_salaries.parquet")
    comp_seasons = sal.groupby("player_id")["season"].apply(set).to_dict()

    pv = None
    if cfg.overlay_enabled:
        pv = pd.read_parquet(interim / "tm_player_valuations.parquet")
        pv_by_player = {pid: g["date"].sort_values().to_numpy()
                        for pid, g in pv.groupby("player_id")}
    as_of = pd.Timestamp(cfg.as_of_date)

    for k in TARGET_HORIZONS:
        target_season = panel["season"] + k
        # Compensation side: a released salary figure for season T+k.
        panel[f"comp_target_observable_t{k}"] = [
            (ts in comp_seasons.get(pid, set()))
            for pid, ts in zip(panel["player_id"], target_season)
        ]
        # Whether the horizon is even reachable within the snapshot.
        horizon_date = panel["prediction_date"] + pd.DateOffset(years=k)
        panel[f"horizon_reached_t{k}"] = horizon_date <= as_of

        if pv is None:
            panel[f"mv_target_observable_t{k}"] = pd.NA
            panel[f"mv_target_lag_days_t{k}"] = pd.NA
            continue

        obs, lag = [], []
        tol = pd.Timedelta(days=TARGET_TOLERANCE_DAYS)
        for tm_id, hd in zip(panel["tm_player_id"], horizon_date):
            dates = pv_by_player.get(tm_id) if pd.notna(tm_id) else None
            if dates is None or len(dates) == 0:
                obs.append(False); lag.append(pd.NA); continue
            after = dates[dates >= hd.to_datetime64()]
            if len(after) and (after[0] - hd.to_datetime64()) <= tol.to_timedelta64():
                obs.append(True)
                lag.append(int((after[0] - hd.to_datetime64()) / pd.Timedelta(days=1)))
            else:
                obs.append(False); lag.append(pd.NA)
        panel[f"mv_target_observable_t{k}"] = obs
        panel[f"mv_target_lag_days_t{k}"] = lag

    return panel


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------

def build(cfg: Config) -> tuple[pd.DataFrame, dict]:
    interim = cfg.path("interim")
    processed = cfg.path("processed")

    panel = build_spine(cfg, interim)
    panel = join_salary(cfg, panel, interim)
    panel = join_market_value(cfg, panel, interim, processed)
    panel = join_transfer_history(cfg, panel, interim)
    panel = add_target_observability(cfg, panel, interim)

    # Roster proxies. `first_observed_season` is computed over the full ASA
    # history, every row of which predates any prediction date in the panel.
    xg_all = pd.read_parquet(interim / "asa_player_xgoals.parquet")
    first_seen = roster_status.first_observed_season(xg_all)
    panel["first_observed_mls_season"] = panel["player_id"].map(first_seen)
    panel["comp_above_max_budget_charge_estimated"] = roster_status.derive_above_max_budget_charge(cfg, panel)
    panel["u22_slot_eligible_estimated"] = roster_status.derive_u22_eligible(
        cfg, panel, first_seen)

    panel = panel.sort_values(["season", "player_id"]).reset_index(drop=True)

    summary = {
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "as_of_date": str(cfg.as_of_date),
        "overlay_enabled": cfg.overlay_enabled,
        "rows": int(len(panel)),
        "unique_players": int(panel["player_id"].nunique()),
        "seasons": sorted(int(s) for s in panel["season"].unique()),
        "in_population_rows": int(panel["in_population"].sum()),
        "excluded_from_team_adjusted": int(panel["exclude_from_team_adjusted"].sum()),
        "multi_club_seasons": int(panel["multi_club_season"].sum()),
        "salary_coverage": round(float(panel["guaranteed_compensation"].notna().mean()), 4),
        "market_value_coverage": round(float(panel["market_value_eur"].notna().mean()), 4),
        "roster_status": {
            "above_max_budget_charge": roster_status.validate_above_max_budget_charge(cfg, panel),
            "u22": roster_status.validate_u22(cfg, panel),
        },
    }

    out = processed / "prediction_points.parquet"
    panel.to_parquet(out, index=False)
    (processed / "_panel_summary.json").write_text(
        jsonio.dumps(summary), encoding="utf-8")
    log.info("wrote %s (%d rows, %d columns)", out, len(panel), panel.shape[1])
    return panel, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    _, summary = build(load_config(a.config))
    hs = summary["roster_status"]["above_max_budget_charge"]
    log.info("comp_above_max_budget_charge_estimated: recall on %d hand-checked DPs = %.0f%%; "
             "%d/%d club-seasons exceed the %d-DP limit",
             hs["known_dp_found_in_panel"], 100 * hs["known_dp_recall"],
             hs["club_seasons_over_dp_limit"], hs["club_seasons_evaluated"],
             hs["dp_limit"])


if __name__ == "__main__":
    main()
