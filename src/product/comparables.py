"""Comparable players (brief §36), built point-in-time or not at all.

Given a player at his prediction date, find historically similar players and show
**what happened to them next**. The value of the component is entirely in that
second half: a similarity score is a curiosity, and a similarity score attached
to five subsequent trajectories is a prior.

The leakage rule, which is stricter than it first looks
-------------------------------------------------------

Brief §36 warns against leakage in historical comparisons and METHODOLOGY §23.5
makes it a gate condition. The obvious reading — *use only features known at the
comparable's own prediction date* — is necessary and **not sufficient**.

The subtler requirement is about the *outcome*. If the target player sits at
season ``S`` and a comparable sits at season ``S'``, the comparable's T+2
trajectory is only knowable at the target's prediction date when ``S' + 2 ≤ S``.
Drawing a comparable from ``S - 1`` and showing "what happened to him next" would
be showing something that had not happened yet — a scout in February ``S+1``
could not have seen it, and a backtest built on it would be reading the future
through a neighbour.

So comparables come from seasons **at least two years earlier** than the target's,
and the cost of that rule is stated rather than hidden: for a 2019 target there
are only two eligible seasons in this panel, and the pool is thin.

Similarity, and why it is computed within season
------------------------------------------------

Each feature is standardised **inside the season it belongs to** — the target
within his, each candidate within his — before any distance is taken. MLS
compensation roughly doubled across this panel, so a raw-units comparison would
make a 2017 player look cheap next to a 2023 player for reasons that have nothing
to do with either of them. Standardising within season compares *relative
positions in their own league*, which is the only comparison that means anything
across eras.

Position is required to match. Playing style is not observable in this data, and
a cross-position similarity would be a number with no soccer behind it.

Usage: imported by :mod:`src.product.scouting`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import Config
from src.utils.logging import get_logger

log = get_logger(__name__)

# A comparable's own T+2 outcome must already be history at the target's
# prediction date. With a two-year horizon that means a two-season gap.
MIN_SEASON_GAP = 2

# Below this many players in a season, a within-season z-score says more about
# the season's thinness than about the player. Guards the failure that produced
# an all-zero target vector -- see `find`.
MIN_SEASON_POPULATION = 30


def _standardise_within_season(frame: pd.DataFrame,
                               features: list[str]) -> pd.DataFrame:
    """Z-score each feature inside its own season.

    A season whose feature is constant (or single-rowed) yields zeros rather
    than infinities — the feature simply carries no discriminating information
    that year, which is the honest encoding of it.
    """
    out = {}
    for feature in features:
        values = pd.to_numeric(frame[feature], errors="coerce")
        grouped = values.groupby(frame["season"])
        mean, sd = grouped.transform("mean"), grouped.transform("std")
        out[feature] = ((values - mean) / sd.replace(0, np.nan)).fillna(0.0)
    return pd.DataFrame(out, index=frame.index)


def find(cfg: Config, panel: pd.DataFrame, player_id: str, season: int,
         k: int | None = None) -> dict:
    """The ``k`` most similar earlier player-seasons, with what happened next."""
    features = list(cfg.require("evaluation", "product", "comparable_features"))
    same_position = bool(cfg.require("evaluation", "product",
                                     "comparable_requires_same_position"))
    k = k or int(cfg.require("evaluation", "product", "comparables_per_player"))

    target_rows = panel[(panel["player_id"] == player_id)
                        & (panel["season"] == season)]
    if target_rows.empty:
        return {"found": False, "reason": "target player-season not in the panel"}
    target = target_rows.iloc[0]

    pool = panel[panel["season"] <= season - MIN_SEASON_GAP]
    if same_position:
        pool = pool[pool["general_position"] == target["general_position"]]
    pool = pool[pool["player_id"] != player_id]
    if len(pool) < k:
        return {"found": False,
                "reason": (f"only {len(pool)} eligible earlier player-seasons; "
                           f"comparables must come from {MIN_SEASON_GAP}+ seasons "
                           f"back so their own outcome is already history at "
                           f"this prediction date")}
    if (panel["season"] == season).sum() < MIN_SEASON_POPULATION:
        return {"found": False,
                "reason": (f"fewer than {MIN_SEASON_POPULATION} players in the "
                           f"target's season, so a within-season standardisation "
                           f"of him would be meaningless")}

    # Standardise inside each season -- and the target's season must be
    # represented by its WHOLE population, not by the target alone.
    #
    # The first version of this concatenated the pool with the single target row
    # and z-scored the result. The target's season group then had exactly one
    # member, so its mean was the target himself, its sd was NaN, and every one
    # of his standardised features came out as 0.0. The nearest neighbours were
    # therefore not players like him at all: they were the players closest to
    # their own season's average. It produced five plausible names for a
    # 22-year-old, four of them aged 26 to 29, and nothing about the output
    # looked wrong.
    target_season = panel[panel["season"] == season]
    pool_raw = pool
    combined = pd.concat([pool, target_season])
    standardised = _standardise_within_season(combined, features)
    pool_z = standardised.iloc[:len(pool)]
    target_position = len(pool) + int(np.flatnonzero(
        (target_season["player_id"] == player_id).to_numpy())[0])
    target_z = standardised.iloc[target_position].to_numpy()

    # COMPLETENESS IS CHECKED ON THE RAW FEATURES, not on the standardised ones.
    # `_standardise_within_season` ends in `.fillna(0.0)`, which is right for a
    # season whose feature is constant and wrong as a completeness test: a
    # genuinely missing value also arrives as 0.0, which is the season mean in
    # standardised units. Checking `np.isfinite` afterwards therefore passes
    # every row, and a player with no recorded output would be compared as
    # though he were exactly average at it.
    if target_rows[features].iloc[0].isna().any():
        return {"found": False,
                "reason": "the target is missing a comparison feature, so a "
                          "distance to him would be a distance to a partly "
                          "imputed player"}

    usable = pool_raw[features].notna().all(axis=1).to_numpy()
    if usable.sum() < k:
        return {"found": False,
                "reason": (f"only {int(usable.sum())} eligible players have every "
                           f"comparison feature recorded")}
    distance = np.sqrt(((pool_z[usable] - target_z) ** 2).sum(axis=1))
    nearest = distance.nsmallest(k).index

    rows = []
    for index in nearest:
        row = pool.loc[index]
        rows.append({
            "player_name": row.get("player_name"),
            "season": int(row["season"]),
            "age": to_number(row.get("age_at_league_year_end")),
            "position": row.get("general_position"),
            "minutes": to_number(row.get("minutes_played")),
            "compensation_usd": to_number(row.get("guaranteed_compensation")),
            "market_value_eur": to_number(row.get("market_value_eur")),
            "distance": round(float(distance.loc[index]), 3),
            # What happened next -- the half that makes this worth showing.
            "subsequent_log_mv_growth": to_number(row.get("obs_log_mv_growth"), 4),
            "subsequent_value_multiple": (
                round(float(np.exp(row["obs_log_mv_growth"])), 2)
                if pd.notna(row.get("obs_log_mv_growth")) else None),
            "broke_out": _boolean(row.get("target_mv_doubled_t2")),
            "sold_for_a_fee": _boolean(row.get("target_any_fee_transfer_t2")),
            "outcome_observed": bool(pd.notna(row.get("obs_log_mv_growth"))),
        })

    observed = [r for r in rows if r["outcome_observed"]]
    return {
        "found": True,
        "target": {"player_name": target.get("player_name"),
                   "season": int(season),
                   "position": target.get("general_position"),
                   "age": to_number(target.get("age_at_league_year_end"))},
        "comparables": rows,
        "eligible_pool": int(len(pool)),
        "seasons_drawn_from": sorted({r["season"] for r in rows}),
        "summary": {
            "n_with_observed_outcome": len(observed),
            "median_subsequent_value_multiple": (
                round(float(np.median([r["subsequent_value_multiple"]
                                       for r in observed])), 2)
                if observed else None),
            "share_that_broke_out": (
                round(float(np.mean([bool(r["broke_out"]) for r in observed])), 3)
                if observed else None),
            "share_sold": (
                round(float(np.mean([bool(r["sold_for_a_fee"]) for r in observed])), 3)
                if observed else None),
        },
        "caveat": (
            f"Comparables are drawn from seasons at least {MIN_SEASON_GAP} years "
            f"earlier, so their own outcomes were already history at this "
            f"player's prediction date. {len(rows) - len(observed)} of {len(rows)} "
            f"have no observed market-value outcome, which is the Transfermarkt "
            f"coverage gap and not an absence of movement. A comparable is a "
            f"prior, not a forecast: five similar players are five observations."),
    }


def to_number(value, digits: int = 2):
    """A rounded float, or None where the value is missing.

    Public because `scouting` needs the same conversion, and two copies of a
    one-line helper is how two copies of a longer one starts.
    """
    return None if pd.isna(value) else round(float(value), digits)


def _boolean(value):
    return None if pd.isna(value) else bool(value)
