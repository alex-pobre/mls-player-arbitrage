"""Season-T performance features: per-90 rates, team context, and the GK set.

Everything here is a **season-T aggregate**, complete before the 1 February T+1
prediction date. That is the whole reason this layer is allowed to exist without
an as-of join: a finished season has a finished box score, and no part of it
arrives later. It would be unsafe under a mid-season prediction convention, and
the leakage audit says so for every column.

Four rules the whole module obeys
---------------------------------

**Rates, not totals.** A total is minutes in disguise. Per-90 rates and minutes
are carried separately so a model can weigh "good" against "played a lot"
instead of being handed their product. Availability gets its own features rather
than being smuggled in through a volume statistic.

**Goals-added is taken above average, not raw.** ASA's ``goals_added_above_avg``
is already benchmarked against a positional average, which is what makes a
centre-back's passing comparable to a winger's on the same axis. Raw
goals-added is not, and is not used.

**Team-relative features are null for a multi-club season, never approximated.**
ASA pools a multi-club season into one row and publishes no per-club minutes
split, so "his share of his team's expected goals" has no referent. Those rows
carry ``exclude_from_team_adjusted`` from Phase 3 and get NULL here — a missing
value a model can be told about, rather than a plausible number that is wrong.

**Goalkeepers are a separate feature set, not a special case of the outfield
one.** ASA publishes distinct GK endpoints; a keeper has no meaningful
``xgoals_p90``. Outfield columns are null for keepers and GK columns are null
for everyone else, so nothing ever ranks a keeper against a striker on a scale
neither of them shares.

Usage: imported by :mod:`src.features.build_model_frame`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

log = get_logger(__name__)

# A season is 34 league matches at 90 minutes. Used to turn ASA's team-level
# `count_games` into the minutes a player could have played.
MINUTES_PER_GAME = 90

# Counting stats from /players/xgoals that become per-90 rates. Everything on
# this list is a volume statistic whose interpretation depends on minutes.
XG_RATE_COLUMNS = (
    "shots", "shots_on_target", "goals", "xgoals", "key_passes",
    "primary_assists", "xassists", "goals_plus_primary_assists",
    "xgoals_plus_xassists", "points_added", "xpoints_added",
    "goals_minus_xgoals", "primary_assists_minus_xassists",
)

# Goals-added action types, outfield and goalkeeper. Enumerated rather than
# discovered from the data so a new action type ASA adds mid-project fails a
# test instead of silently widening the feature matrix.
GA_ACTIONS = ("Dribbling", "Fouling", "Interrupting", "Passing", "Receiving",
              "Shooting")
GK_GA_ACTIONS = ("Claiming", "Fielding", "Handling", "Passing", "Shotstopping",
                 "Sweeping")


def _per90(values: pd.Series, minutes: pd.Series) -> pd.Series:
    """Rate per 90 minutes, null where there are no minutes to divide by."""
    m = pd.to_numeric(minutes, errors="coerce")
    v = pd.to_numeric(values, errors="coerce")
    return (v / m * MINUTES_PER_GAME).where(m > 0)


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    n = pd.to_numeric(num, errors="coerce")
    d = pd.to_numeric(den, errors="coerce")
    return (n / d).where(d > 0)


# --------------------------------------------------------------------------
# outfield
# --------------------------------------------------------------------------

def outfield_rates(xg: pd.DataFrame) -> pd.DataFrame:
    """Per-90 attacking and possession-value rates from ``/players/xgoals``."""
    out = xg[["player_id", "season"]].copy()
    for col in XG_RATE_COLUMNS:
        out[f"{col}_p90"] = _per90(xg[col], xg["minutes_played"])

    # Two ratios that are genuinely rates already, and are more interpretable
    # than either of their components alone.
    out["shot_accuracy"] = _safe_ratio(xg["shots_on_target"], xg["shots"])
    out["xgoals_per_shot"] = _safe_ratio(xg["xgoals"], xg["shots"])
    return out


def passing_features(xp: pd.DataFrame) -> pd.DataFrame:
    """Passing volume, difficulty and involvement from ``/players/xpass``.

    ``passes_completed_over_expected_p100`` is ASA's own normalisation and is
    kept as published — re-deriving it per 90 would measure passing volume a
    second time rather than passing quality.
    """
    out = xp[["player_id", "season"]].copy()
    out["attempted_passes_p90"] = _per90(xp["attempted_passes"], xp["minutes_played"])
    out["pass_completion_percentage"] = xp["pass_completion_percentage"]
    out["xpass_completion_percentage"] = xp["xpass_completion_percentage"]
    out["passes_completed_over_expected_p100"] = xp["passes_completed_over_expected_p100"]
    out["avg_pass_distance_yds"] = xp["avg_distance_yds"]
    out["avg_vertical_pass_distance_yds"] = xp["avg_vertical_distance_yds"]
    out["share_team_touches"] = xp["share_team_touches"]
    out["count_games"] = xp["count_games"]
    return out


def goals_added(ga: pd.DataFrame, actions: tuple[str, ...], prefix: str) -> pd.DataFrame:
    """One column per action type, above average, per 90.

    The long table carries one row per (player, season, action type) with the
    same season minutes repeated, so minutes are taken once per player-season
    rather than summed across the six rows.
    """
    unexpected = set(ga["action_type"].unique()) - set(actions)
    if unexpected:
        raise ValueError(
            f"unrecognised goals-added action types {sorted(unexpected)} -- the "
            f"feature set is enumerated in performance.py and must be updated "
            f"deliberately, not widened by whatever the source returns")

    minutes = ga.groupby(["player_id", "season"])["minutes_played"].max()
    wide = ga.pivot_table(index=["player_id", "season"], columns="action_type",
                          values="goals_added_above_avg", aggfunc="sum")
    wide = wide.reindex(columns=list(actions))

    out = pd.DataFrame(index=wide.index)
    for action in actions:
        out[f"{prefix}{action.lower()}_p90"] = _per90(wide[action], minutes)
    out[f"{prefix}total_p90"] = _per90(wide.sum(axis=1, min_count=1), minutes)
    return out.reset_index()


# --------------------------------------------------------------------------
# availability
# --------------------------------------------------------------------------

def availability(spine: pd.DataFrame, team_xg: pd.DataFrame) -> pd.DataFrame:
    """How much of the season the player was actually available for.

    The denominator is his club's own fixture count, not a nominal 34: seasons
    differ (2020 ran 23 games) and expansion clubs do not always play a full
    schedule. A multi-club season has no single club, so it takes the mean
    fixture count of the season instead — availability is about the player's
    exposure, and using the league's schedule there is a better approximation
    than dropping the feature.
    """
    games = team_xg.set_index(["season", "team_id"])["count_games"]
    season_mean = team_xg.groupby("season")["count_games"].mean()

    idx = pd.MultiIndex.from_arrays([spine["season"], spine["team_id"]])
    club_games = pd.Series(games.reindex(idx).to_numpy(), index=spine.index)
    club_games = club_games.fillna(spine["season"].map(season_mean))

    out = spine[["player_id", "season"]].copy()
    out["team_games_scheduled"] = club_games
    # `available_minutes` is `team_games_scheduled * 90` and correlates with it
    # at exactly 1.000. It stays a local, not a column: shipping a deterministic
    # restatement of another feature is the kind of thing brief section 19's
    # multicollinearity audit exists to catch, and putting it there deliberately
    # would be worse than missing it.
    available = club_games * MINUTES_PER_GAME
    out["minutes_share_of_available"] = _safe_ratio(
        spine["minutes_played"], available)
    return out


# --------------------------------------------------------------------------
# team context and possession adjustment
# --------------------------------------------------------------------------

def team_context(spine: pd.DataFrame, team_xg: pd.DataFrame,
                 team_xp: pd.DataFrame) -> pd.DataFrame:
    """The environment season T's output was produced in.

    Brief section 14: a player's raw numbers are a joint product of the player
    and the side around him, and comparing across clubs without saying so
    treats a Miami forward and an expansion-side forward as though they faced
    the same task.

    NULL for every row flagged ``exclude_from_team_adjusted`` — a pooled
    multi-club season has no single environment to describe.
    """
    t = team_xg.merge(team_xp, on=["season", "team_id"], how="left",
                      suffixes=("", "_xp"))
    t["team_xgoals_for_p_game"] = _safe_ratio(t["xgoals_for"], t["count_games"])
    t["team_xgoals_against_p_game"] = _safe_ratio(t["xgoals_against"], t["count_games"])
    t["team_points_per_game"] = _safe_ratio(t["points"], t["count_games"])
    # Possession proxy. ASA publishes no possession share, but passes attempted
    # for and against are a standard stand-in and are on the same table.
    t["team_possession_proxy"] = _safe_ratio(
        t["attempted_passes_for"],
        t["attempted_passes_for"] + t["attempted_passes_against"])

    keep = ["season", "team_id", "team_xgoals_for_p_game",
            "team_xgoals_against_p_game", "team_points_per_game",
            "team_possession_proxy", "xgoals_for"]
    out = spine[["player_id", "season", "team_id", "exclude_from_team_adjusted"]].merge(
        t[keep], on=["season", "team_id"], how="left")

    # Share of the club's expected goals the player was responsible for. A
    # team-relative measure by construction: the same six xG mean different
    # things in a side that created sixty and one that created thirty.
    out["xg_plus_xa_share_of_team"] = _safe_ratio(
        spine["xgoals_plus_xassists"].to_numpy() if "xgoals_plus_xassists" in spine
        else pd.Series(np.nan, index=spine.index),
        out["xgoals_for"])

    blocked = out["exclude_from_team_adjusted"].astype(bool)
    cols = ["team_xgoals_for_p_game", "team_xgoals_against_p_game",
            "team_points_per_game", "team_possession_proxy",
            "xg_plus_xa_share_of_team"]
    out.loc[blocked, cols] = np.nan
    return out[["player_id", "season", *cols]]


def possession_adjust(frame: pd.DataFrame) -> pd.DataFrame:
    """Possession-adjust the defensive rate, which time without the ball inflates.

    A defender in a side that holds 60% of the ball has 40% of the match to
    intercept in; one in a side that holds 40% has 60%. The standard correction
    rescales the rate to a neutral 50% share. Applied only to interrupting —
    the one goals-added component that is a defensive-opportunity count — and
    null wherever the possession proxy is (which is every multi-club row).
    """
    out = frame[["player_id", "season"]].copy()
    out_of_possession = 1 - frame["team_possession_proxy"]
    out["ga_interrupting_p90_padj"] = (
        frame["ga_interrupting_p90"] * (0.5 / out_of_possession)
    ).where(out_of_possession > 0)
    return out


# --------------------------------------------------------------------------
# goalkeepers
# --------------------------------------------------------------------------

def goalkeeper_features(gk_xg: pd.DataFrame, gk_ga: pd.DataFrame) -> pd.DataFrame:
    """The goalkeeper set, on its own scale.

    ``gk_goals_minus_xgoals_p90`` is the shot-stopping quantity: goals conceded
    against the expected goals of the shots faced, so a keeper behind a porous
    defence is not punished for the volume. Its sign follows the source —
    negative is good, fewer goals conceded than expected — and the data
    dictionary says so rather than quietly flipping it.
    """
    out = gk_xg[["player_id", "season"]].copy()
    m = gk_xg["minutes_played"]
    out["gk_shots_faced_p90"] = _per90(gk_xg["shots_faced"], m)
    out["gk_goals_conceded_p90"] = _per90(gk_xg["goals_conceded"], m)
    out["gk_saves_p90"] = _per90(gk_xg["saves"], m)
    out["gk_xgoals_faced_p90"] = _per90(gk_xg["xgoals_gk_faced"], m)
    out["gk_goals_minus_xgoals_p90"] = _per90(gk_xg["goals_minus_xgoals_gk"], m)
    out["gk_save_percentage"] = _safe_ratio(gk_xg["saves"], gk_xg["shots_faced"])
    out["gk_share_headed_shots"] = gk_xg["share_headed_shots"]

    ga = goals_added(gk_ga, GK_GA_ACTIONS, prefix="gk_ga_")
    return out.merge(ga, on=["player_id", "season"], how="outer")


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------

def build(panel: pd.DataFrame, interim: Path) -> pd.DataFrame:
    """All season-T performance features, keyed on (player_id, season).

    Returns a frame aligned to ``panel``'s keys. Outfield columns are null for
    keepers, goalkeeper columns are null for everyone else, and team-relative
    columns are null for a pooled multi-club season.
    """
    seasons = set(panel["season"].unique())
    def load(name: str) -> pd.DataFrame:
        d = pd.read_parquet(interim / f"{name}.parquet")
        return d[d["season"].isin(seasons)].copy()

    xg = load("asa_player_xgoals")
    xp = load("asa_player_xpass")
    ga = load("asa_player_goals_added")
    gk_xg = load("asa_goalkeeper_xgoals")
    gk_ga = load("asa_goalkeeper_goals_added")
    team_xg = load("asa_team_xgoals")
    team_xp = load("asa_team_xpass")

    keys = panel[["player_id", "season", "team_id", "minutes_played",
                  "exclude_from_team_adjusted", "general_position"]].copy()
    keys = keys.merge(xg[["player_id", "season", "xgoals_plus_xassists"]],
                      on=["player_id", "season"], how="left")

    feats = panel[["player_id", "season"]].copy()
    for part in (outfield_rates(xg), passing_features(xp),
                 goals_added(ga, GA_ACTIONS, prefix="ga_"),
                 availability(keys, team_xg),
                 team_context(keys, team_xg, team_xp)):
        feats = feats.merge(part, on=["player_id", "season"], how="left")

    feats = feats.merge(possession_adjust(feats), on=["player_id", "season"], how="left")
    feats = feats.merge(goalkeeper_features(gk_xg, gk_ga),
                        on=["player_id", "season"], how="left")

    # Enforce the two-scales rule on the artifact, not just in the docstring.
    is_gk = keys["general_position"].eq("GK").to_numpy()
    feats.insert(2, "is_goalkeeper", is_gk)
    gk_cols = [c for c in feats.columns if c.startswith("gk_")]
    outfield_cols = [c for c in feats.columns
                     if c not in gk_cols
                     and c not in ("player_id", "season", "is_goalkeeper",
                                   "team_games_scheduled",
                                   "minutes_share_of_available", "count_games")]
    feats.loc[is_gk, outfield_cols] = np.nan
    feats.loc[~is_gk, gk_cols] = np.nan

    log.info("performance features: %d columns (%d outfield, %d goalkeeper) "
             "for %d rows; %d GK rows",
             feats.shape[1] - 2, len(outfield_cols), len(gk_cols), len(feats),
             int(is_gk.sum()))
    return feats
