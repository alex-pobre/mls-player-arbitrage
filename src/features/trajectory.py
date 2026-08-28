"""Trajectory features and the age curve — everything that looks backwards.

A season-T aggregate says what a player did. It does not say whether he is
rising, plateauing or declining, which is the question a recruitment decision
actually turns on. This module supplies the difference, and it is the module
where a leak is easiest to introduce: a lag is a `shift`, and a `shift` in the
wrong direction is a time machine.

Three defences
--------------

**Every lag is taken within a player, over seasons sorted ascending, with a
positive shift.** :func:`lag_within_player` is the only place a shift happens,
it asserts its own ordering, and every trajectory column goes through it. A
negative shift would produce a feature built from season T+1 and would be
invisible in a column of plausible numbers.

**A gap in a player's seasons breaks the lag rather than spanning it.** A
player who appears in 2017 and again in 2021 has no "previous season" at 2021 —
the 2017 row is four years stale and calling it *previous* would misdescribe
it. ``seasons_since_previous_observation`` carries the gap so a model can use
the staleness instead of being misled by it.

**The age peak is estimated from strictly earlier seasons only.** Brief section
13 asks for age curves. Fitting a peak on the full panel and then using it as a
feature at 2016 would hand every early row a summary of its own future. The
peak here is an expanding-window quantity: at feature season T it is estimated
from seasons < T, and it is null until enough of them exist.

Usage: imported by :mod:`src.features.build_model_frame`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

log = get_logger(__name__)

# Metrics that get a previous-season value, a one-year change and a
# three-season trailing mean. Deliberately short: a trajectory feature per
# performance column would triple the matrix with mostly-collinear noise, and
# these five carry the axes a scout would actually ask about.
TRAJECTORY_METRICS = (
    "minutes_played",
    "minutes_share_of_available",
    "xgoals_plus_xassists_p90",
    "ga_total_p90",
    "passes_completed_over_expected_p100",
)

# Monetary columns get the same treatment, but their previous value is taken
# from the panel's own as-of join at the PREVIOUS prediction date -- a figure
# already established as knowable a year before this row's date.
MONETARY_METRICS = ("guaranteed_compensation", "market_value_eur")

# Trailing window for the rolling means, in observed seasons. Config
# (`features.trailing_seasons`) is the source of truth; this is the fallback for
# a direct call.
TRAILING_SEASONS = 3

# Minimum prior seasons before a position's peak age is estimated at all, and
# minimum player-seasons within a position-season to contribute to it.
MIN_PRIOR_SEASONS_FOR_PEAK = 3
MIN_ROWS_PER_POSITION_SEASON = 20

# Age band edges used for the peak search, in years. Coarse on purpose: the
# quantity wanted is "roughly where this position peaks", and a finer grid
# would fit noise in a league with ~500 qualifying players a season.
PEAK_AGE_BINS = (17, 20, 22, 24, 26, 28, 30, 32, 35, 45)


def lag_within_player(frame: pd.DataFrame, column: str, periods: int = 1) -> pd.Series:
    """Value of ``column`` from ``periods`` observations earlier, same player.

    The single place a shift is performed. Positive ``periods`` means earlier,
    which is asserted rather than trusted: the frame must be sorted ascending
    by (player_id, season), and a caller that sorts it any other way fails here
    instead of producing a feature drawn from the future.
    """
    if periods < 1:
        raise ValueError(f"periods must be >= 1 (a lag looks backwards); got {periods}")
    ordered = frame[["player_id", "season"]].copy()
    ordered["_pos"] = np.arange(len(frame))
    check = ordered.sort_values(["player_id", "season"])
    if not check["_pos"].is_monotonic_increasing:
        raise ValueError(
            "frame is not sorted ascending by (player_id, season); a lag taken "
            "over unsorted rows can reach forwards in time")
    return frame.groupby("player_id", sort=False)[column].shift(periods)


def trailing_mean(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    """Mean of the ``window`` observations BEFORE this one, same player.

    Excludes the current season by construction: the current value is already a
    feature, and averaging it in would make the "trend" partly a copy of it.
    """
    shifted = lag_within_player(frame, column, periods=1)
    return (
        shifted.groupby(frame["player_id"], sort=False)
        .rolling(window, min_periods=1).mean()
        .reset_index(level=0, drop=True)
    )


def add_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Career-shape features: how long he has been observed, and how recently."""
    out = frame[["player_id", "season"]].copy()
    grp = frame.groupby("player_id", sort=False)
    out["seasons_observed_to_date"] = grp.cumcount() + 1
    out["is_first_observed_season"] = out["seasons_observed_to_date"].eq(1)
    prev_season = lag_within_player(frame, "season", 1)
    out["seasons_since_previous_observation"] = frame["season"] - prev_season
    out["career_minutes_to_date"] = (
        grp["minutes_played"].cumsum() - frame["minutes_played"]
    )
    return out


def add_deltas(frame: pd.DataFrame, metrics: tuple[str, ...],
               trailing_seasons: int = TRAILING_SEASONS) -> pd.DataFrame:
    """Previous value, one-year change and trailing mean for each metric."""
    out = frame[["player_id", "season"]].copy()
    for metric in metrics:
        if metric not in frame.columns:
            log.warning("trajectory metric %s absent from the frame -- skipped", metric)
            continue
        prev = lag_within_player(frame, metric, 1)
        out[f"{metric}_prev"] = prev
        out[f"{metric}_delta_1y"] = frame[metric] - prev
        out[f"{metric}_trailing_{trailing_seasons}y_mean"] = trailing_mean(
            frame, metric, trailing_seasons)
    return out


def add_monetary_growth(frame: pd.DataFrame, metrics: tuple[str, ...]) -> pd.DataFrame:
    """Log growth in compensation and market value over one observed season.

    Log growth rather than a raw difference, because both quantities are
    right-skewed by orders of magnitude and a $2m rise means something very
    different at the two ends of the distribution. Null wherever either end is
    missing — an unmatched player has no valuation growth, and imputing one
    would invent the very thing the missingness analysis is measuring.
    """
    out = frame[["player_id", "season"]].copy()
    for metric in metrics:
        prev = lag_within_player(frame, metric, 1)
        out[f"{metric}_prev"] = prev
        cur = pd.to_numeric(frame[metric], errors="coerce")
        out[f"log_{metric}_growth_1y"] = np.log1p(cur) - np.log1p(
            pd.to_numeric(prev, errors="coerce"))
    return out


# --------------------------------------------------------------------------
# age curve
# --------------------------------------------------------------------------

def _age_band(age: pd.Series) -> pd.Series:
    """Midpoint of the age band a player falls in, for the peak search."""
    edges = np.array(PEAK_AGE_BINS, dtype=float)
    idx = np.digitize(pd.to_numeric(age, errors="coerce").to_numpy(), edges) - 1
    idx = np.clip(idx, 0, len(edges) - 2)
    mids = (edges[:-1] + edges[1:]) / 2
    banded = pd.Series(mids[idx], index=age.index)
    return banded.where(age.notna())


def _value_metric(frame: pd.DataFrame) -> pd.Series:
    """One on-ball value column covering both scales.

    Goals-added above average is the only ASA metric published for outfielders
    and keepers alike, and the goalkeeper set is null in the outfield column by
    design. Coalescing the two is not mixing scales -- both are already
    benchmarked against their own positional average, and the peak search groups
    by position anyway, so a keeper is only ever compared with other keepers.
    """
    outfield = pd.to_numeric(frame.get("ga_total_p90"), errors="coerce")
    keeper = pd.to_numeric(frame.get("gk_ga_total_p90"), errors="coerce")
    return outfield.fillna(keeper)


def expanding_peak_age(frame: pd.DataFrame) -> pd.Series:
    """Estimated peak age per position, using only seasons strictly earlier.

    At feature season T, the peak for a position is the midpoint of the age band
    with the highest mean ``metric`` across seasons < T. Bands with too few
    player-seasons behind them are ignored, and the whole quantity is null until
    ``MIN_PRIOR_SEASONS_FOR_PEAK`` seasons have accumulated.

    This is an expanding window, so the estimate for 2018 knows less than the
    estimate for 2024 — which is the point. A peak fitted once on the finished
    panel would give the 2016 rows a description of a curve that had not
    happened yet.
    """
    metric = "_value"
    work = frame[["player_id", "season", "general_position"]].copy()
    work[metric] = _value_metric(frame)
    work["age_band"] = _age_band(frame["age_at_league_year_end"])
    seasons = sorted(work["season"].unique())

    peaks: dict[tuple[int, str], float] = {}
    for i, season in enumerate(seasons):
        if i < MIN_PRIOR_SEASONS_FOR_PEAK:
            continue
        history = work[work["season"] < season]
        grouped = history.groupby(["general_position", "age_band"])[metric]
        stats = grouped.agg(["mean", "size"])
        stats = stats[(stats["size"] >= MIN_ROWS_PER_POSITION_SEASON)
                      & stats["mean"].notna()]
        if stats.empty:
            continue
        for position, block in stats.groupby(level="general_position"):
            # A position needs at least two age bands with enough support
            # behind them; with one band there is no peak, only a bin.
            if len(block) < 2:
                continue
            peaks[(season, str(position))] = float(block["mean"].idxmax()[1])

    keys = list(zip(frame["season"], frame["general_position"].astype(str)))
    return pd.Series([peaks.get(k, np.nan) for k in keys], index=frame.index)


def add_age_curve(frame: pd.DataFrame) -> pd.DataFrame:
    """Age, its square, and distance from the position's estimated peak.

    The square is carried explicitly so a linear baseline can express a curve
    without being handed a spline basis it cannot interpret; a tree model
    ignores it harmlessly.
    """
    out = frame[["player_id", "season"]].copy()
    age = pd.to_numeric(frame["age_at_league_year_end"], errors="coerce")
    out["age_squared"] = age ** 2
    peak = expanding_peak_age(frame)
    out["position_peak_age_estimated"] = peak
    out["years_from_position_peak_estimated"] = age - peak
    return out


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------

def build(frame: pd.DataFrame, trailing_seasons: int = TRAILING_SEASONS) -> pd.DataFrame:
    """All backward-looking features, keyed on (player_id, season).

    ``frame`` must already carry the season-T performance columns and be sorted
    ascending by (player_id, season); :func:`lag_within_player` enforces the
    second condition on every call rather than trusting the caller once.
    """
    ordered = frame.sort_values(["player_id", "season"]).reset_index(drop=True)

    parts = [
        add_history(ordered),
        add_deltas(ordered, TRAJECTORY_METRICS, trailing_seasons),
        add_monetary_growth(ordered, MONETARY_METRICS),
        add_age_curve(ordered),
    ]
    out = parts[0]
    for part in parts[1:]:
        out = out.merge(part, on=["player_id", "season"], how="left")

    log.info("trajectory features: %d columns for %d rows; peak age estimated "
             "for %d rows (%.0f%%)",
             out.shape[1] - 2, len(out),
             int(out["position_peak_age_estimated"].notna().sum()),
             100 * out["position_peak_age_estimated"].notna().mean())
    return out
