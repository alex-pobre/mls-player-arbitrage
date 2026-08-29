"""The feature registry, and the two documents generated from it.

Brief section 43 asks for a feature registry; section 25 asks for
``LEAKAGE_AUDIT.md``; section 20 asks for a monetary-feature audit with a fixed
set of fields; section 44 asks for ``DATA_DICTIONARY.md``. All four describe the
same underlying object from different angles, so there is one declaration here
and the documents are rendered from it.

That is a deliberate engineering choice rather than a convenience. A leakage
audit maintained by hand drifts from the code the moment a column is added, and
a drifted leakage audit is worse than none — it reassures a reader about a
panel that no longer exists. :func:`audit_coverage` fails loudly when a panel
column has no registry entry, so adding a column without declaring its leakage
status breaks the build instead of quietly widening the gap.

Every entry answers the question brief section 47 poses for each feature:
*could an analyst realistically have known this at the prediction date?*

Usage:
    python -m src.features.registry
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from dataclasses import asdict, dataclass, field

import pandas as pd

from src.utils.config import (
    DEFAULT_CONFIG_PATH,
    Config,
    load_config,
    project_root,
)
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

PREDICTION_POINTS = "prediction_points"
MODEL_FRAME = "model_frame"

DATA_DICTIONARY = "DATA_DICTIONARY.md"
LEAKAGE_AUDIT = "LEAKAGE_AUDIT.md"


@dataclass(frozen=True)
class Entry:
    """One panel column, with its lineage and its leakage verdict.

    Fields follow brief section 43 (registry) and, for monetary columns,
    section 20's required audit fields.
    """

    name: str
    source: str
    transformation: str
    meaning: str
    # Section 25's required leakage fields.
    available_at_prediction_date: bool
    future_information_possible: bool
    safe_for_model: bool
    reason: str
    # Section 20's additional fields, meaningful only for monetary columns.
    monetary: bool = False
    observation_date_column: str = ""
    derived_from_target: bool = False
    mathematically_dependent_on: tuple[str, ...] = field(default_factory=tuple)
    # How a later phase may use it.
    model_usage: str = "feature"
    # Which artifact the column lives in. `prediction_points` is the
    # point-in-time raw material; `model_frame` is what Phase 5 fits on. Both
    # are guarded: a column in either table with no entry here fails the build.
    table: str = "prediction_points"


# Recurring reasons, named once so the same judgement reads identically
# everywhere it applies.
R_ASOF = ("Joined as-of against the prediction date; the observation's own date "
          "and staleness travel with it and are asserted non-negative in tests.")
R_SEASON_COMPLETE = ("Season T aggregate, complete before the 1 February T+1 "
                     "prediction date. Would be unsafe under a mid-season "
                     "prediction convention.")
R_STATIC = "Player attribute, stable and knowable well before the prediction date."
R_SEASON_RATE = (
    "Season T rate, computed from a season that had finished before the "
    "prediction date. Per 90 minutes rather than as a total, so it measures "
    "output and not playing time; minutes travel separately.")
R_TEAM_CONTEXT = (
    "Season T team aggregate, complete before the prediction date. NULL for a "
    "pooled multi-club season, where the totals belong to no single club and "
    "ASA publishes no per-club minutes split.")
R_LAG = (
    "Built only from seasons at or before T, by a shift that asserts its own "
    "row ordering (`trajectory.lag_within_player`). Null in a player's first "
    "observed season, which is information rather than a defect.")
R_TARGET = (
    "TARGET. Describes the future by construction and must never enter a "
    "feature matrix. Null where the horizon has not been reached or the "
    "outcome was not observed; never imputed, because target missingness is "
    "itself an outcome (brief sections 12 and 46).")
R_BOOKKEEPING = ("Bookkeeping for the missingness analysis. Describes whether a "
                 "FUTURE outcome exists, so it must never enter a feature "
                 "matrix.")

REGISTRY: tuple[Entry, ...] = (
    # -- identity and frame -------------------------------------------------
    Entry("player_id", "ASA /players", "none (native stable ID)",
          "Canonical player identifier; ASA owns identity for this project.",
          True, False, False, "Identifier, not a feature. Encoding it would fit player "
          "identity rather than player characteristics.", model_usage="key"),
    Entry("season", "ASA /players/xgoals", "none",
          "Feature season T.", True, False, False,
          "Fold key for temporal validation. Not a feature: including it invites "
          "the model to extrapolate a time trend it cannot validate.",
          model_usage="key"),
    Entry("prediction_date", "derived", "1 February of season + 1",
          "The timestamp every join in this row respects.",
          True, False, False, "Metadata. Defines what the row knows.", model_usage="key"),
    Entry("player_name", "ASA /players", "none", "Display name.",
          True, False, False, "Presentation and manual review only.", model_usage="display"),
    Entry("in_population", "derived", "minutes_played >= configured threshold",
          "Whether the row meets the modelling inclusion threshold.",
          True, False, False, "Population filter, set from ASA and never from "
          "Transfermarkt match success.", model_usage="filter"),

    # -- player characteristics ---------------------------------------------
    Entry("birth_date", "ASA /players", "parsed to date", "Date of birth.",
          True, False, False, R_STATIC + " Used to derive age, not used directly.",
          model_usage="derivation input"),
    Entry("age_at_prediction_date", "derived", "(prediction_date - birth_date) / 365.25",
          "Fractional age on the prediction date.", True, False, True, R_STATIC),
    Entry("age_at_league_year_end", "derived", "(31 Dec of season - birth_date) / 365.25",
          "Fractional age at the end of the League Year.", True, False, True, R_STATIC),
    Entry("nationality", "ASA /players", "none", "Nationality as ASA records it.",
          True, False, True, R_STATIC),
    Entry("height_cm", "ASA /players", "feet+inches converted to centimetres",
          "Listed height.", True, False, True, R_STATIC + " Missing for 4.9% of the population."),
    Entry("primary_broad_position", "ASA /players", "none", "Career-level broad position.",
          True, False, True, R_STATIC),
    Entry("primary_general_position", "ASA /players", "none", "Career-level position.",
          True, False, True, R_STATIC),
    Entry("general_position", "ASA /players/xgoals", "none",
          "Position in season T specifically.", True, False, True,
          R_SEASON_COMPLETE + " Preferred over the career-level field, which is a "
          "present-day summary."),
    Entry("first_observed_mls_season", "ASA /players/xgoals", "min(season) over all ASA rows",
          "First season the player appears in MLS performance data.",
          True, False, True,
          "Backward-looking. Distinct from ASA's season_name career list, which is "
          "forward-looking and is dropped at the interim boundary."),

    # -- playing time and performance ---------------------------------------
    Entry("minutes_played", "ASA /players/xgoals", "none", "League minutes in season T.",
          True, False, True, R_SEASON_COMPLETE),
    Entry("team_id", "ASA /players/xgoals", "NULL when the season spans >1 club",
          "Single-club attribution for season T.", True, False, True,
          R_SEASON_COMPLETE + " NULL rather than a guessed first element."),
    Entry("team_ids", "ASA /players/xgoals", "comma-joined club list",
          "Every club the player appeared for in season T.", True, False, False,
          "Reference only; the multi-club decision is carried by the flags below.",
          model_usage="reference"),
    Entry("n_teams", "ASA /players/xgoals", "length of the club list",
          "Number of clubs in season T.", True, False, True, R_SEASON_COMPLETE),
    Entry("multi_club_season", "derived", "n_teams > 1",
          "Whether season T's totals pool more than one club.", True, False, True,
          R_SEASON_COMPLETE + " Carried as a feature per the Phase 3 decision."),
    Entry("exclude_from_team_adjusted", "derived",
          "multi_club_season OR team_id is null",
          "Whether this row may enter team-adjusted features.", True, False, False,
          "Contract with Phase 4: pooled multi-club totals cannot be attributed to "
          "one team environment, and ASA publishes no per-club minutes split, so "
          "minutes-weighting would invent an attribution.", model_usage="filter"),

    # -- compensation (monetary) --------------------------------------------
    Entry("base_salary", "ASA /players/salaries (MLSPA)", "as-of join on mlspa_release",
          "Published base salary.", True, False, True, R_ASOF,
          monetary=True, observation_date_column="salary_observed_at",
          mathematically_dependent_on=("guaranteed_compensation",)),
    Entry("guaranteed_compensation", "ASA /players/salaries (MLSPA)",
          "as-of join on mlspa_release",
          "Base salary plus amortised signing bonuses and acquisition costs — the "
          "closest observable proxy for what a club committed to sign the player.",
          True, False, True, R_ASOF,
          monetary=True, observation_date_column="salary_observed_at",
          mathematically_dependent_on=("base_salary",)),
    Entry("salary_observed_at", "ASA /players/salaries", "mlspa_release of the row used",
          "Publication date of the compensation figure in this row.",
          True, False, False, "Provenance. Asserted <= prediction_date in tests.",
          model_usage="provenance"),
    Entry("salary_staleness_days", "derived", "prediction_date - salary_observed_at",
          "Age of the compensation observation at the prediction date.",
          True, False, True,
          "A stale figure is a materially different feature from a fresh one, so the "
          "difference is exposed rather than hidden."),
    Entry("salary_season", "ASA /players/salaries", "season of the row used",
          "Which season the compensation figure describes.", True, False, True,
          "Asserted never greater than `season`: a T+1 salary reaching a season-T "
          "row is the exact failure the event-grained salary table prevents."),
    Entry("salary_is_for_feature_season", "derived", "salary_season == season",
          "Whether the compensation observation describes season T itself.",
          True, False, True, "Informative: a player absent from the final season-T "
          "release carries an older figure, which is genuinely what a club knew."),
    Entry("salary_season_lag", "derived", "season - salary_season",
          "How many seasons back the compensation observation is.",
          True, False, True, "As above."),
    Entry("salary_team_id", "ASA /players/salaries", "club on the salary row",
          "Club recorded against the compensation figure.", True, False, False,
          "Reference; team context comes from the performance side.",
          model_usage="reference"),
    Entry("comp_above_max_budget_charge_estimated", "derived",
          "guaranteed_compensation > published Maximum Salary Budget Charge for the season",
          "ESTIMATED compensation tier. NOT Designated Player status: TAM buys "
          "budget charges down, and 85% of club-seasons exceed the three-DP limit "
          "under this flag.",
          True, False, True,
          "Threshold is a published league figure with a named source per season, "
          "not a quantile of our own salary distribution.",
          monetary=True, observation_date_column="salary_observed_at",
          mathematically_dependent_on=("guaranteed_compensation",)),
    Entry("u22_slot_eligible_estimated", "derived",
          "season >= 2021 AND completed age at 31 Dec <= 22 AND season == first_observed_mls_season",
          "ESTIMATED U22 Initiative slot eligibility. Eligibility, not occupancy — "
          "slot occupancy is not observable.",
          True, False, True,
          "Uses only age and first observed MLS season. The Phase 1 proposal to use "
          "contract timing was unusable: contract history does not exist and "
          "contract_expiration_date is banned."),

    # -- market value (monetary, overlay) -----------------------------------
    Entry("tm_player_id", "player_identity_map", "crosswalk lookup",
          "Transfermarkt identifier where one was resolved.", True, False, False,
          "Identifier.", model_usage="key"),
    Entry("tm_matched", "player_identity_map", "tm_player_id is not null",
          "Whether the player resolved to Transfermarkt.", True, False, True,
          "Carried as an OBSERVED COVARIATE, never as a population filter. "
          "Phase 2 showed match status is informative: players who leave MLS are "
          "14.6pp less likely to be matched."),
    Entry("market_value_eur", "TM player_valuations", "as-of join on valuation date",
          "Last Transfermarkt valuation at or before the prediction date.",
          True, False, True,
          R_ASOF + " Sourced exclusively from the dated valuations table, never from "
          "players.csv's undated market_value_in_eur.",
          monetary=True, observation_date_column="mv_observed_at"),
    Entry("mv_observed_at", "TM player_valuations", "date of the valuation used",
          "When the valuation in this row was published.", True, False, False,
          "Provenance. Asserted <= prediction_date in tests.", model_usage="provenance"),
    Entry("mv_staleness_days", "derived", "prediction_date - mv_observed_at",
          "Age of the valuation at the prediction date.", True, False, True,
          "Point-in-time carry-forward raises coverage above the naive "
          "'valued in year T' measure; this column is what stops that being "
          "mistaken for extra information."),

    # -- transfer history ---------------------------------------------------
    Entry("prior_transfers_known", "TM transfers", "count of events classified `known` at P",
          "Transfers certainly complete before the prediction date.",
          True, False, True,
          "Window-boundary dates are expanded into intervals first; only events "
          "whose whole interval precedes P are counted."),
    Entry("prior_transfers_with_fee_known", "TM transfers", "as above, restricted to fee > 0",
          "Fee-bearing transfers certainly complete before P.", True, False, True,
          "As above. Fee = 0 conflates free, loan and undisclosed; no transfer_type "
          "column exists to separate them.",
          monetary=True, observation_date_column="prediction_date"),
    Entry("prior_transfers_ambiguous", "TM transfers",
          "count of events whose interval straddles P",
          "Events that cannot be placed on either side of the prediction date.",
          True, False, True,
          "Counted, excluded from the known totals, and exposed so the exclusion is "
          "visible rather than implicit."),
    Entry("days_since_last_known_transfer", "TM transfers",
          "prediction_date - latest `known` event date",
          "Recency of the last certainly-complete move.", True, False, True, R_ASOF),

    # -- target observability (never features) ------------------------------
    Entry("comp_target_observable_t2", "ASA /players/salaries",
          "does a release exist for season T+2", "Whether a T+2 compensation "
          "outcome can be observed.", False, True, False, R_BOOKKEEPING,
          model_usage="missingness analysis"),
    Entry("comp_target_observable_t3", "ASA /players/salaries",
          "does a release exist for season T+3", "As above at T+3.",
          False, True, False, R_BOOKKEEPING, model_usage="missingness analysis"),
    Entry("mv_target_observable_t2", "TM player_valuations",
          "valuation within tolerance after P+2y", "Whether a T+2 market-value "
          "outcome can be observed.", False, True, False, R_BOOKKEEPING,
          model_usage="missingness analysis"),
    Entry("mv_target_observable_t3", "TM player_valuations",
          "valuation within tolerance after P+3y", "As above at T+3.",
          False, True, False, R_BOOKKEEPING, model_usage="missingness analysis"),
    Entry("mv_target_lag_days_t2", "TM player_valuations",
          "days from P+2y to the first valuation after it",
          "How far past the horizon the T+2 outcome sits.", False, True, False,
          R_BOOKKEEPING, model_usage="missingness analysis"),
    Entry("mv_target_lag_days_t3", "TM player_valuations",
          "days from P+3y to the first valuation after it", "As above at T+3.",
          False, True, False, R_BOOKKEEPING, model_usage="missingness analysis"),
    Entry("horizon_reached_t2", "derived", "P + 2 years <= as_of_date",
          "Whether the T+2 horizon falls inside the snapshot.", True, False, False,
          "Structural: distinguishes 'no outcome' from 'outcome not yet due'.",
          model_usage="missingness analysis"),
    Entry("horizon_reached_t3", "derived", "P + 3 years <= as_of_date",
          "As above at T+3.", True, False, False,
          "Structural.", model_usage="missingness analysis"),
)


# --------------------------------------------------------------------------
# Phase 4 -- `model_frame`
# --------------------------------------------------------------------------
#
# Families that share a derivation share a declaration. Writing the same reason
# out fourteen times for fourteen per-90 rates would not make the audit more
# honest; it would make a difference between two of them harder to notice. The
# columns that need individual judgement get individual entries below.


def _rate_entry(name: str, source: str, meaning: str, **kw) -> Entry:
    return Entry(name, source, "value / minutes_played * 90", meaning,
                 True, False, True, R_SEASON_RATE, table=MODEL_FRAME, **kw)


def _p90_family(source: str, columns: dict[str, str]) -> tuple[Entry, ...]:
    return tuple(_rate_entry(f"{c}_p90", source, m) for c, m in columns.items())


def _trajectory_family(metric: str, label: str) -> tuple[Entry, ...]:
    return (
        Entry(f"{metric}_prev", "model_frame", "value at the previous observed season",
              f"{label} in the player's previous observed season.",
              True, False, True, R_LAG, table=MODEL_FRAME),
        Entry(f"{metric}_delta_1y", "model_frame", "season T value minus the previous",
              f"One-season change in {label.lower()}.",
              True, False, True, R_LAG, table=MODEL_FRAME),
        Entry(f"{metric}_trailing_3y_mean", "model_frame",
              "mean over the 3 observed seasons BEFORE T",
              f"Trailing level of {label.lower()}, excluding season T itself.",
              True, False, True,
              R_LAG + " Excludes season T, so the trend is not partly a copy of "
              "the current value.", table=MODEL_FRAME),
    )


def _target_entry(name: str, source: str, transformation: str, meaning: str,
                  **kw) -> Entry:
    horizon = name[-2:]
    return Entry(name, source, transformation, meaning,
                 False, True, False, R_TARGET, model_usage="target",
                 # `derived_from_target` reads oddly for a target until you ask
                 # what section 20's table is for: it flags every column a
                 # feature matrix must not contain, and a target is the clearest
                 # case there is.
                 derived_from_target=True,
                 observation_date_column=f"prediction_date + {horizon[-1]} years",
                 table=MODEL_FRAME, **kw)


MODEL_FRAME_REGISTRY: tuple[Entry, ...] = (
    # -- scale separation ----------------------------------------------------
    Entry("is_goalkeeper", "ASA /players/xgoals", "general_position == 'GK' in season T",
          "Which feature set applies to this row.", True, False, True,
          "Structural. Outfield columns are null for these rows and goalkeeper "
          "columns null for the rest, so the two scales cannot be compared by "
          "accident.", table=MODEL_FRAME),

    # -- outfield attacking rates -------------------------------------------
    *_p90_family("ASA /players/xgoals", {
        "shots": "Shots per 90.",
        "shots_on_target": "Shots on target per 90.",
        "goals": "Goals per 90.",
        "xgoals": "Expected goals per 90.",
        "key_passes": "Passes leading to a shot, per 90.",
        "primary_assists": "Primary assists per 90.",
        "xassists": "Expected assists per 90.",
        "goals_plus_primary_assists": "Combined goal involvements per 90.",
        "xgoals_plus_xassists": "Combined expected involvements per 90.",
        "points_added": "League points added by the player's goal contributions, per 90.",
        "xpoints_added": "Expected points added, per 90.",
        "goals_minus_xgoals": "Finishing above expectation, per 90.",
        "primary_assists_minus_xassists": "Assisting above expectation, per 90.",
    }),
    Entry("shot_accuracy", "ASA /players/xgoals", "shots_on_target / shots",
          "Share of shots on target.", True, False, True,
          R_SEASON_RATE + " A ratio already, so it is not divided by minutes a "
          "second time.", table=MODEL_FRAME),
    Entry("xgoals_per_shot", "ASA /players/xgoals", "xgoals / shots",
          "Average quality of the chances the player took.", True, False, True,
          R_SEASON_RATE + " Separates chance quality from chance volume, which "
          "xgoals_p90 confounds.", table=MODEL_FRAME),

    # -- passing -------------------------------------------------------------
    _rate_entry("attempted_passes_p90", "ASA /players/xpass", "Passing volume per 90."),
    Entry("pass_completion_percentage", "ASA /players/xpass", "none (published rate)",
          "Share of passes completed.", True, False, True, R_SEASON_COMPLETE,
          table=MODEL_FRAME),
    Entry("xpass_completion_percentage", "ASA /players/xpass", "none (published rate)",
          "Completion rate expected given the difficulty of the passes attempted.",
          True, False, True, R_SEASON_COMPLETE, table=MODEL_FRAME),
    Entry("passes_completed_over_expected_p100", "ASA /players/xpass",
          "none (ASA's own per-100 normalisation)",
          "Passing above expectation, per 100 passes.", True, False, True,
          R_SEASON_COMPLETE + " Kept as published: re-deriving it per 90 would "
          "measure passing volume a second time rather than passing quality.",
          table=MODEL_FRAME),
    Entry("avg_pass_distance_yds", "ASA /players/xpass", "none",
          "Mean pass length — a role descriptor, not a quality one.",
          True, False, True, R_SEASON_COMPLETE, table=MODEL_FRAME),
    Entry("avg_vertical_pass_distance_yds", "ASA /players/xpass", "none",
          "Mean forward progression per pass.", True, False, True,
          R_SEASON_COMPLETE, table=MODEL_FRAME),
    Entry("share_team_touches", "ASA /players/xpass", "none",
          "Share of his team's touches the player took.", True, False, True,
          R_SEASON_COMPLETE + " An involvement measure, and the closest thing "
          "ASA publishes to a usage rate.", table=MODEL_FRAME),
    Entry("count_games", "ASA /players/xpass", "none",
          "Appearances in season T.", True, False, True, R_SEASON_COMPLETE,
          table=MODEL_FRAME),

    # -- goals added ---------------------------------------------------------
    *tuple(
        Entry(f"ga_{a}_p90", "ASA /players/goals-added",
              "goals_added_above_avg for the action type, per 90",
              f"Goals added above a positional average through {d}, per 90.",
              True, False, True,
              R_SEASON_RATE + " Taken ABOVE AVERAGE, not raw: the benchmark is "
              "what makes a centre-back's passing comparable to a winger's on "
              "the same axis.", table=MODEL_FRAME)
        for a, d in (("dribbling", "carrying the ball"),
                     ("fouling", "fouls won and conceded"),
                     ("interrupting", "defensive interventions"),
                     ("passing", "passing"),
                     ("receiving", "getting into dangerous positions"),
                     ("shooting", "shooting"))
    ),
    Entry("ga_total_p90", "ASA /players/goals-added",
          "sum of the six action types, per 90",
          "Total on-ball value added above a positional average, per 90.",
          True, False, True,
          R_SEASON_RATE + " The single best available summary of outfield "
          "on-ball contribution, and the metric the age-peak search uses.",
          table=MODEL_FRAME),

    # -- availability --------------------------------------------------------
    Entry("team_games_scheduled", "ASA /teams/xgoals", "count_games for the club in T",
          "Fixtures the player's club actually played in season T.",
          True, False, True,
          "Season T team aggregate. The denominator for availability, taken "
          "from the club's own schedule rather than a nominal 34: 2020 ran 23 "
          "games and expansion clubs do not always play a full season.",
          table=MODEL_FRAME),
    Entry("minutes_share_of_available", "derived",
          "minutes_played / (team_games_scheduled * 90)",
          "Share of his club's league minutes the player was on the pitch for.",
          True, False, True,
          R_SEASON_COMPLETE + " Brief section 13's availability feature. "
          "**Exceeds 1.0 on 365 of 5,515 population rows (6.6%), to a maximum "
          "of 1.14.** The cause is measured, not assumed: those players made no "
          "more appearances than their club played fixtures, so it is not extra "
          "competitions — ASA counts elapsed minutes including stoppage time, "
          "and an ever-present player therefore accumulates slightly more than "
          "90 per match. The values are NOT clipped. A clip would turn 'played "
          "every minute of a long season' into 'played every minute', which is "
          "the distinction the feature exists to make.", table=MODEL_FRAME),

    # -- team context and possession ----------------------------------------
    Entry("team_xgoals_for_p_game", "ASA /teams/xgoals", "xgoals_for / count_games",
          "Attacking strength of the side the player played in.",
          True, False, True, R_TEAM_CONTEXT, table=MODEL_FRAME),
    Entry("team_xgoals_against_p_game", "ASA /teams/xgoals",
          "xgoals_against / count_games",
          "Defensive weakness of the side the player played in.",
          True, False, True, R_TEAM_CONTEXT, table=MODEL_FRAME),
    Entry("team_points_per_game", "ASA /teams/xgoals", "points / count_games",
          "League standing of the side, per game.", True, False, True,
          R_TEAM_CONTEXT, table=MODEL_FRAME),
    Entry("team_possession_proxy", "ASA /teams/xpass",
          "passes_for / (passes_for + passes_against)",
          "Stand-in for possession share. ASA publishes no possession figure.",
          True, False, True,
          R_TEAM_CONTEXT + " A PROXY, and named one: passes attempted is a "
          "standard stand-in for possession but is not possession.",
          table=MODEL_FRAME),
    Entry("xg_plus_xa_share_of_team", "derived",
          "player xgoals_plus_xassists / team xgoals_for",
          "Share of his club's expected goals the player was responsible for.",
          True, False, True,
          R_TEAM_CONTEXT + " Brief section 14's team-relative measure: the same "
          "six expected goals mean different things in a side that created "
          "sixty and one that created thirty.", table=MODEL_FRAME),
    Entry("ga_interrupting_p90_padj", "derived",
          "ga_interrupting_p90 * 0.5 / (1 - team_possession_proxy)",
          "Defensive value added, rescaled to a neutral 50% possession share.",
          True, False, True,
          R_TEAM_CONTEXT + " A defender in a side holding 60% of the ball has "
          "40% of the match to intercept in. Applied only to interrupting, the "
          "one component that is a defensive-opportunity count.",
          table=MODEL_FRAME),

    # -- goalkeepers ---------------------------------------------------------
    *_p90_family("ASA /goalkeepers/xgoals", {
        "gk_shots_faced": "Shots faced per 90 — workload, not quality.",
        "gk_goals_conceded": "Goals conceded per 90.",
        "gk_saves": "Saves per 90.",
        "gk_xgoals_faced": "Expected goals of the shots faced, per 90.",
    }),
    Entry("gk_goals_minus_xgoals_p90", "ASA /goalkeepers/xgoals",
          "goals_minus_xgoals_gk / minutes * 90",
          "Shot-stopping against expectation, per 90. NEGATIVE IS GOOD — fewer "
          "goals conceded than the shots faced implied.", True, False, True,
          R_SEASON_RATE + " The sign follows the source rather than being "
          "quietly flipped; a flipped sign that nobody documented is how a "
          "keeper ranking ends up upside down.", table=MODEL_FRAME),
    Entry("gk_save_percentage", "ASA /goalkeepers/xgoals", "saves / shots_faced",
          "Share of shots faced that were saved.", True, False, True,
          R_SEASON_RATE + " Uncorrected for shot quality; "
          "gk_goals_minus_xgoals_p90 is the corrected version.",
          table=MODEL_FRAME),
    Entry("gk_share_headed_shots", "ASA /goalkeepers/xgoals", "none",
          "Share of shots faced that were headers — a defensive-style "
          "descriptor of the side in front of him.", True, False, True,
          R_SEASON_COMPLETE, table=MODEL_FRAME),
    *tuple(
        Entry(f"gk_ga_{a}_p90", "ASA /goalkeepers/goals-added",
              "goals_added_above_avg for the action type, per 90",
              f"Goalkeeper value added above average through {d}, per 90.",
              True, False, True, R_SEASON_RATE, table=MODEL_FRAME)
        for a, d in (("claiming", "claiming crosses"),
                     ("fielding", "fielding loose balls"),
                     ("handling", "handling"),
                     ("passing", "distribution"),
                     ("shotstopping", "shot-stopping"),
                     ("sweeping", "sweeping behind the defence"))
    ),
    Entry("gk_ga_total_p90", "ASA /goalkeepers/goals-added",
          "sum of the six goalkeeper action types, per 90",
          "Total goalkeeper value added above average, per 90.",
          True, False, True, R_SEASON_RATE, table=MODEL_FRAME),

    # -- career shape --------------------------------------------------------
    Entry("seasons_observed_to_date", "derived",
          "count of the player's ASA seasons at or before T",
          "How many seasons of MLS history this row rests on.",
          True, False, True, R_LAG, table=MODEL_FRAME),
    Entry("is_first_observed_season", "derived", "seasons_observed_to_date == 1",
          "Whether season T is the first MLS season observed for this player.",
          True, False, True,
          R_LAG + " Also the flag that explains every null trajectory column on "
          "the row, so a model is told why they are missing.", table=MODEL_FRAME),
    Entry("seasons_since_previous_observation", "derived",
          "season - previous observed season",
          "Gap since the player was last seen in MLS.", True, False, True,
          R_LAG + " A player seen in 2017 and again in 2021 has no 'previous "
          "season' worth the name; the gap is carried so the staleness is a "
          "feature rather than a silent misdescription.", table=MODEL_FRAME),
    Entry("career_minutes_to_date", "derived",
          "cumulative minutes over seasons STRICTLY BEFORE T",
          "MLS minutes accumulated before season T.", True, False, True,
          R_LAG + " Excludes season T, which is already a feature.",
          table=MODEL_FRAME),

    # -- trajectory ----------------------------------------------------------
    *_trajectory_family("minutes_played", "League minutes"),
    *_trajectory_family("minutes_share_of_available", "Availability"),
    *_trajectory_family("xgoals_plus_xassists_p90", "Expected goal involvement per 90"),
    *_trajectory_family("ga_total_p90", "On-ball value added per 90"),
    *_trajectory_family("passes_completed_over_expected_p100", "Passing above expectation"),

    Entry("guaranteed_compensation_prev", "model_frame",
          "as-of compensation at the PREVIOUS prediction date",
          "What the player was paid a year earlier.", True, False, True,
          R_LAG + " Taken from the panel's own as-of join one row back, so it "
          "was knowable a full year before this row's prediction date.",
          monetary=True, observation_date_column="salary_observed_at",
          table=MODEL_FRAME),
    Entry("log_guaranteed_compensation_growth_1y", "derived",
          "log1p(comp at T) - log1p(comp at T-1)",
          "One-season log growth in compensation.", True, False, True,
          R_LAG + " Log growth rather than a difference: both ends span orders "
          "of magnitude and a $2m rise means different things at each.",
          monetary=True, observation_date_column="salary_observed_at",
          mathematically_dependent_on=("guaranteed_compensation",
                                       "guaranteed_compensation_prev"),
          table=MODEL_FRAME),
    Entry("market_value_eur_prev", "model_frame",
          "as-of valuation at the PREVIOUS prediction date",
          "What the player was valued at a year earlier.", True, False, True,
          R_LAG + " Null for an unmatched player, and never imputed — the "
          "missingness is the survivorship signal the analysis measures.",
          monetary=True, observation_date_column="mv_observed_at",
          table=MODEL_FRAME),
    Entry("log_market_value_eur_growth_1y", "derived",
          "log1p(value at T) - log1p(value at T-1)",
          "One-season log growth in market value.", True, False, True,
          R_LAG + " CIRCULARITY WARNING: Transfermarkt anchors each valuation "
          "on the previous one, so this is partly a description of the "
          "valuer's updating rule. DISCOVERY 8.2 requires the Model A / Model "
          "B split precisely here.",
          monetary=True, observation_date_column="mv_observed_at",
          mathematically_dependent_on=("market_value_eur", "market_value_eur_prev"),
          table=MODEL_FRAME),

    # -- age curve -----------------------------------------------------------
    Entry("age_squared", "derived", "age_at_league_year_end ** 2",
          "Quadratic age term.", True, False, True,
          R_STATIC + " Carried explicitly so a linear baseline can express a "
          "curve; a tree model ignores it harmlessly.", table=MODEL_FRAME),
    Entry("position_peak_age_estimated", "derived",
          "age band with the highest mean ga_total_p90 among seasons STRICTLY "
          "BEFORE T, per position",
          "ESTIMATED peak age for the player's position, as it could have been "
          "known at the prediction date.", True, False, True,
          "Expanding-window estimate. Fitting a peak on the finished panel and "
          "using it at 2016 would hand that row a summary of its own future, so "
          "the estimate at T sees only seasons < T and is null until three have "
          "accumulated. The 2018 estimate is therefore worse than the 2024 one, "
          "which is the honest state of the world rather than a defect.",
          table=MODEL_FRAME),
    Entry("years_from_position_peak_estimated", "derived",
          "age_at_league_year_end - position_peak_age_estimated",
          "Years either side of the position's estimated peak.",
          True, False, True,
          "Same expanding-window construction as the peak it is measured from.",
          mathematically_dependent_on=("age_at_league_year_end",
                                       "position_peak_age_estimated"),
          table=MODEL_FRAME),

    # -- targets: Track 1, compensation --------------------------------------
    _target_entry("target_log_comp_t2", "ASA /players/salaries (MLSPA)",
                  "log1p(guaranteed compensation for season T+2)",
                  "TRACK 1 PRIMARY. What the player was paid two seasons on.",
                  monetary=True),
    _target_entry("target_comp_doubled_t2", "derived",
                  "compensation at T+2 >= 2x compensation at the prediction date",
                  "TRACK 1 breakout flag at T+2."),
    _target_entry("target_log_comp_t3", "ASA /players/salaries (MLSPA)",
                  "log1p(guaranteed compensation for season T+3)",
                  "Track 1 at T+3.", monetary=True),
    _target_entry("target_comp_doubled_t3", "derived",
                  "compensation at T+3 >= 2x compensation at the prediction date",
                  "Track 1 breakout flag at T+3."),

    # -- targets: Track 2, market value --------------------------------------
    _target_entry("target_log_mv_t2", "TM player_valuations",
                  "log1p(first valuation within 365d after P+2y)",
                  "TRACK 2 PRIMARY. Transfermarkt's valuation two years on.",
                  monetary=True),
    _target_entry("target_mv_doubled_t2", "derived",
                  "valuation at T+2 >= 2x valuation at the prediction date",
                  "TRACK 2 breakout flag at T+2."),
    _target_entry("target_log_mv_t3", "TM player_valuations",
                  "log1p(first valuation within 365d after P+3y)",
                  "Track 2 at T+3 — three usable cohorts, reported as secondary.",
                  monetary=True),
    _target_entry("target_mv_doubled_t3", "derived",
                  "valuation at T+3 >= 2x valuation at the prediction date",
                  "Track 2 breakout flag at T+3."),

    # -- targets: transfer outcomes ------------------------------------------
    _target_entry("target_any_fee_transfer_t2", "TM transfers",
                  "any fee > 0 move wholly inside (P, P+2y]",
                  "PRIMARY TRANSFER TARGET. The only variant every rolling-origin "
                  "fold supports (reports/transfer_target_power.md)."),
    _target_entry("target_significant_transfer_t2", "TM transfers",
                  "any move at or above the configured threshold inside (P, P+2y]",
                  "Secondary. Power verdict MARGINAL: 2 of 5 folds. Reported "
                  "with that verdict attached, never as a headline."),
    _target_entry("target_max_transfer_fee_eur_t2", "TM transfers",
                  "largest fee > 0 inside (P, P+2y]",
                  "Fee magnitude, CONDITIONAL ON A SALE. Null when none happened: "
                  "a fee of zero and no transfer are different states.",
                  monetary=True),
    _target_entry("target_any_fee_transfer_t3", "TM transfers",
                  "any fee > 0 move wholly inside (P, P+3y]",
                  "As at T+2, over three years."),
    _target_entry("target_significant_transfer_t3", "TM transfers",
                  "any move at or above the threshold inside (P, P+3y]",
                  "Secondary. Power verdict MARGINAL."),
    _target_entry("target_max_transfer_fee_eur_t3", "TM transfers",
                  "largest fee > 0 inside (P, P+3y]",
                  "Fee magnitude at T+3, conditional on a sale.", monetary=True),
    Entry("transfer_target_ambiguous_t2", "TM transfers",
          "count of events overlapping (P, P+2y] without being contained by it",
          "Moves that cannot be placed inside or outside the label window.",
          False, True, False,
          "Bookkeeping for the target side. An event that may or may not have "
          "happened by the horizon cannot be a label for it; excluding it "
          "silently would make the exclusion invisible.",
          model_usage="missingness analysis", table=MODEL_FRAME),
    Entry("transfer_target_ambiguous_t3", "TM transfers",
          "as above over (P, P+3y]", "As above at T+3.",
          False, True, False, "Bookkeeping for the target side.",
          model_usage="missingness analysis", table=MODEL_FRAME),
)

# Fields present in a source but deliberately excluded from the panel, with the
# reason. Section 25 asks what was checked, not only what was kept — an audit
# that lists only the survivors cannot be checked for omissions.
BANNED: tuple[tuple[str, str, str], ...] = (
    ("market_value_in_eur", "TM players.csv",
     "Present-day snapshot with no observation date. Encodes the target's future "
     "directly. Market value comes exclusively from the dated valuations table."),
    ("highest_market_value_in_eur", "TM players.csv",
     "Career maximum as of today — close to a labelled answer for the target."),
    ("contract_expiration_date", "TM players.csv",
     "Present-day snapshot. Named in DISCOVERY.md 7.1 and the reason the Phase 1 "
     "u22_eligible proposal had to be rebuilt without contract timing."),
    ("current_club_id / current_club_name", "TM players.csv",
     "Future club membership."),
    ("last_season", "TM players.csv",
     "Encodes how long the player remained in coverage — survival."),
    ("international_caps / international_goals", "TM players.csv",
     "Career-to-date as of today, with no date to filter on."),
    ("season_name", "ASA /players",
     "Full MLS career season list, including seasons after the prediction date. "
     "Leaks both survival and continued employment. Dropped at the interim "
     "boundary, not left for a later phase to remember."),
    ("transfers.market_value_in_eur", "TM transfers",
     "The valuation at transfer date. Near-circular with a fee target, and "
     "Transfermarkt revalues in response to transfers."),
    ("clubs.domestic_competition_id (as history)", "TM clubs.csv",
     "Each club's present-day competition. Valid as a label today, invalid as a "
     "statement about a past season."),
)


ALL_ENTRIES: tuple[Entry, ...] = REGISTRY + MODEL_FRAME_REGISTRY

# The two audited artifacts, and the columns each is allowed to inherit from the
# other. `model_frame` carries a subset of `prediction_points` forward unchanged;
# those columns keep their original declaration rather than being redeclared,
# because two declarations of one column are two things that can disagree.
AUDITED_TABLES = {
    PREDICTION_POINTS: "prediction_points.parquet",
    MODEL_FRAME: "model_frame.parquet",
}


def audit_coverage(cfg: Config) -> dict:
    """Every column of every audited table must have a registry entry, and vice versa.

    The guard that keeps this document honest. A new column with no declared
    leakage status fails here rather than silently entering a table with no
    audit trail — and since Phase 4 that includes the model frame, where the
    features and the targets live and where a mistake would actually cost
    something.
    """
    processed = cfg.path("processed")
    declared_by_table = {
        PREDICTION_POINTS: {e.name for e in REGISTRY},
        MODEL_FRAME: {e.name for e in ALL_ENTRIES},
    }

    tables = {}
    for table, filename in AUDITED_TABLES.items():
        path = processed / filename
        if not path.exists():
            tables[table] = {"present": False, "columns": 0,
                             "undeclared_columns": [], "declared_but_absent": [],
                             "complete": False}
            continue
        actual = set(pd.read_parquet(path).columns)
        declared = declared_by_table[table]
        own = {e.name for e in ALL_ENTRIES if e.table == table}
        tables[table] = {
            "present": True,
            "columns": len(actual),
            "undeclared_columns": sorted(actual - declared),
            # A column declared FOR THIS TABLE that is not in it. Entries owned
            # by the other table are carried, not missing.
            "declared_but_absent": sorted(own - actual),
            "complete": not (actual - declared) and not (own - actual),
        }

    return {
        "tables": tables,
        "registry_entries": len(ALL_ENTRIES),
        # Kept for the documents and for callers that predate the second table.
        "panel_columns": tables[PREDICTION_POINTS]["columns"],
        "undeclared_columns": tables[PREDICTION_POINTS]["undeclared_columns"],
        "declared_but_absent": tables[PREDICTION_POINTS]["declared_but_absent"],
        "complete": all(t["complete"] for t in tables.values() if t["present"]),
    }


# The identity map is not a panel column, so it has no registry entry -- but
# `tm_player_id` and every market-value column downstream inherit its confidence,
# and a reader who does not know which tier produced a row cannot judge it. The
# per-tier rates below are read from the review's own output rather than
# transcribed, so they cannot drift from the measurement.
IDENTITY_MAP_COLUMNS: tuple[tuple[str, str], ...] = (
    ("canonical_player_id", "ASA player_id. ASA owns identity; the spine needs no matching."),
    ("source", "Which system the row describes -- `asa` or `transfermarkt`."),
    ("source_player_id", "The matched identifier, or null. THIS IS THE JOIN KEY: "
                         "a proposal never populates it, so no downstream join can "
                         "pick up a candidate no one has accepted."),
    ("source_name", "The matched record's name as that source spells it."),
    ("matching_method", "The tier that produced the match. `no_match` when none did."),
    ("confidence", "Tier confidence, or 1.00 once a reviewer has confirmed the row."),
    ("accepted_via", "`auto_tier` if the accept policy merged it, `manual_review` if "
                     "a human verdict promoted it, empty if it is not a match."),
    ("proposed_source_player_id", "A candidate the policy declined to merge. Carried "
                                  "so the pair stays reviewable; never a join key, and "
                                  "cleared once a reviewer decides it either way."),
    ("proposed_source_name", "That candidate's name."),
    ("proposed_method", "The tier that produced the proposal."),
    ("proposed_confidence", "That tier's confidence."),
    ("manual_review_flag", "False only for an exact name+DOB agreement or a row a "
                           "human has already ruled on."),
    ("no_match_reason", "Why there is no match. `tier_not_auto_accepted` means a "
                        "candidate EXISTS and was withheld -- distinct from "
                        "`no_tm_record_for_dob`, which is absence from the "
                        "redistribution, and from `manual_review_rejected`."),
    ("in_population", "Whether the player meets the >=500-minute frame. Set from ASA, "
                      "never from match success."),
)


def identity_review_results(cfg: Config) -> dict | None:
    """Per-tier error rates from the last `python -m src.data.identity_review` run.

    Returns None on a fresh clone that has not run the review, so the dictionary
    degrades to a pointer rather than inventing numbers.
    """
    path = cfg.path("reports") / "identity_review.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_identity_map_section(cfg: Config) -> list[str]:
    """The identity map's schema and, crucially, its per-tier confidence."""
    L = [
        "## The identity map",
        "",
        "`data/processed/player_identity_map.parquet` — the ASA ↔ Transfermarkt "
        "crosswalk that `tm_player_id` and every market-value column are read "
        "through. It is not part of the panel, so it has no registry entry above, "
        "but the confidence attaching to those columns is decided here.",
        "",
        "| Column | Meaning |",
        "| --- | --- |",
    ]
    for name, meaning in IDENTITY_MAP_COLUMNS:
        L.append(f"| `{name}` | {meaning} |")

    res = identity_review_results(cfg)
    L += [
        "",
        "### Error rate by matching tier",
        "",
        "**Do not use a pooled error rate for this table.** The tiers differ by "
        "more than an order of magnitude, and the pooled 17.5% first reported in "
        "Phase 3 was misleading in both directions: it overstated the risk in the "
        "tier carrying almost all the rows and understated it in the small tiers "
        "that were nearly all wrong. Which tier produced a row is the only thing "
        "that tells you what confidence it deserves.",
        "",
    ]
    if res is None:
        L += ["_Not yet measured in this working copy. Run "
              "`python -m src.data.identity_review` to regenerate._", ""]
        return L

    L += [
        f"Measured on a seeded stratified sample of {res['reviewed']} of the "
        f"{res['non_exact_candidates']} non-exact candidates, adjudicated by hand "
        "against name, date of birth, nationality, position and height. "
        "`data/external/identity_review_adjudications.csv` holds the verdicts and "
        "the evidence for each.",
        "",
        "| Tier | Merged into the map | Candidates | Decided | Wrong | Error rate | 95% Wilson |",
        "| --- | :---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for method, m in sorted(res["by_method"].items(),
                            key=lambda kv: -(kv[1]["error_rate"] or 0)):
        rate = "—" if m["error_rate"] is None else f"{100 * m['error_rate']:.1f}%"
        ci = ("—" if m["error_rate"] is None else
              f"{100 * m['error_rate_ci95'][0]:.0f}%–{100 * m['error_rate_ci95'][1]:.0f}%")
        L.append(f"| `{method}` | {'yes' if m['merged_by_policy'] else 'proposal only'} | "
                 f"{m['candidates']} | {m['decided']} | {m['incorrect']} | {rate} | {ci} |")

    prev, cur = res["previous_policy"], res["current_policy"]
    L += [
        f"| `exact_name_dob` | yes | {res['exact_matches']:,} | not sampled | — | — | "
        "zero name+DOB ambiguity across the population (Phase 2) |",
        "",
        "A tier marked *proposal only* records its candidate in the `proposed_*` "
        "columns and stops. It reaches `source_player_id` only if a reviewer "
        "records a `correct` verdict, which is why `accepted_via` exists: it "
        "separates rows the machine merged from rows a person did.",
        "",
        "### Match rate",
        "",
        "| | Matched | Rate | Status |",
        "| --- | ---: | ---: | --- |",
        f"| Previous policy (all tiers merged, any shared token) | {prev['matched']:,} | "
        f"{100 * prev['match_rate']:.1f}% | observed |",
        f"| Current policy, before any human verdict | {cur['matched']:,} | "
        f"{100 * cur['match_rate']:.1f}% | observed |",
        f"| After the reviewer's rejections and promotions | "
        f"{res['matched_after_adjudication']:,} | "
        f"{100 * res['match_rate_after_adjudication']:.1f}% | observed |",
        f"| Less the errors expected in the merged rows nobody reviewed "
        f"({res['expected_incorrect_remaining']}) | — | "
        f"{100 * res['corrected_match_rate']:.1f}% "
        f"[{100 * res['corrected_match_rate_ci95'][0]:.1f}%, "
        f"{100 * res['corrected_match_rate_ci95'][1]:.1f}%] | estimated |",
        "",
        f"Of the {res['population']:,} players in the modelling population. The "
        "population frame is set from ASA minutes and never from match success — "
        "an unmatched player stays in it, with a reason code.",
        "",
        "Full derivation, including what the accept policy recovers without any "
        "human verdict at all, in `reports/identity_review.md`.",
        "",
    ]
    return L


def render_data_dictionary(cfg: Config, coverage: dict) -> str:
    L = [
        "# DATA_DICTIONARY.md",
        "",
        "**Generated** by `python -m src.features.registry` from the declarations "
        "in `src/features/registry.py`. Do not edit by hand — edit the registry, "
        "which is also what the leakage audit is rendered from, so the two cannot "
        "disagree.",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}",
        "",
        "Two tables, both audited here and both guarded: a column in either with "
        "no declaration fails the build.",
        "",
        "| Table | Columns | What it is |",
        "| --- | ---: | --- |",
        f"| `data/processed/prediction_points.parquet` | "
        f"{coverage['tables'][PREDICTION_POINTS]['columns']} | The point-in-time "
        "raw material. One row per (player, feature season), every monetary value "
        "joined as-of the prediction date, nothing derived. |",
        f"| `data/processed/model_frame.parquet` | "
        f"{coverage['tables'][MODEL_FRAME]['columns']} | What Phase 5 fits on: a "
        "subset of the panel carried forward unchanged, plus the engineered "
        "features and the targets. |",
        "",
        "The unit is one **prediction point**: a player, a feature season T, and a "
        "prediction date of 1 February of T+1. Every value in the row was knowable "
        "on that date unless the Usage column says otherwise — and `target` in "
        "that column means the opposite: the value describes the future by "
        "construction and must never enter a feature matrix.",
        "",
        "## `prediction_points` — the point-in-time panel",
        "",
        "| Column | Source | Transformation | Meaning | Usage |",
        "| --- | --- | --- | --- | --- |",
    ]
    for e in REGISTRY:
        L.append(f"| `{e.name}` | {e.source} | {e.transformation} | {e.meaning} | "
                 f"{e.model_usage} |")

    features = [e for e in MODEL_FRAME_REGISTRY if e.model_usage != "target"]
    tgts = [e for e in MODEL_FRAME_REGISTRY if e.model_usage == "target"]
    L += [
        "",
        "## `model_frame` — features",
        "",
        f"{len(features)} engineered columns, on top of the panel columns carried "
        "forward. Season-T rates are safe because a finished season has a finished "
        "box score; trajectory columns are safe because every shift looks "
        "backwards and asserts its own row ordering.",
        "",
        "| Column | Source | Transformation | Meaning | Usage |",
        "| --- | --- | --- | --- | --- |",
    ]
    for e in features:
        L.append(f"| `{e.name}` | {e.source} | {e.transformation} | {e.meaning} | "
                 f"{e.model_usage} |")
    L += [
        "",
        "## `model_frame` — targets",
        "",
        f"{len(tgts)} columns. **None may enter a feature matrix.** Each is null "
        "where the horizon has not been reached or the outcome was not observed, "
        "and none is ever imputed: target missingness is an outcome in its own "
        "right, not a gap to be filled.",
        "",
        "| Column | Source | Transformation | Meaning |",
        "| --- | --- | --- | --- |",
    ]
    for e in tgts:
        L.append(f"| `{e.name}` | {e.source} | {e.transformation} | {e.meaning} |")
    L += [
        "",
        "## Fields deliberately excluded",
        "",
        "Listed so the audit can be checked for omissions rather than only for "
        "what survived.",
        "",
        "| Field | Source | Why excluded |",
        "| --- | --- | --- |",
    ]
    for name, src, why in BANNED:
        L.append(f"| `{name}` | {src} | {why} |")
    L.append("")
    L += render_identity_map_section(cfg)
    return "\n".join(L)


def render_leakage_audit(cfg: Config, coverage: dict) -> str:
    monetary = [e for e in ALL_ENTRIES if e.monetary]
    unsafe = [e for e in ALL_ENTRIES if not e.safe_for_model]
    future = [e for e in ALL_ENTRIES if e.future_information_possible]

    L = [
        "# LEAKAGE_AUDIT.md",
        "",
        "**Generated** by `python -m src.features.registry`. The declarations live "
        "in `src/features/registry.py` beside the code, and a panel column with no "
        "declaration fails the build. A leakage audit maintained separately from "
        "the panel drifts the moment a column is added, and a drifted audit is "
        "worse than none: it reassures a reader about a table that no longer "
        "exists.",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}",
        f"Snapshot (`as_of_date`): {cfg.as_of_date}",
        "",
        "## The question this answers",
        "",
        "Brief section 25: *\"What exactly did the model know when making each "
        "historical prediction?\"*",
        "",
        "**Answer: everything dated at or before 1 February of the year following "
        "the feature season, and nothing else.** Every monetary value is joined "
        "as-of that timestamp and arrives with its own observation date and a "
        "staleness in days. Every transfer is expanded into a plausible event "
        "interval and classified against that timestamp before it can contribute "
        "to a count.",
        "",
        "## Structural defences",
        "",
        "Leakage here is prevented by table design rather than by review "
        "discipline, because review discipline does not survive a phase change.",
        "",
        "| Defence | What it prevents | Where |",
        "| --- | --- | --- |",
        "| Salary is stored at `player × season × mlspa_release` grain | Collapsing "
        "compensation to an undated annual attribute, after which a T+1 release "
        "can reach a season-T row | `build_interim.build_asa` |",
        "| Valuations are stored at `player × valuation_date` grain | \"The 2023 "
        "value\", which silently mixes an August and a December batch | "
        "`build_interim.build_transfermarkt` |",
        "| `players.csv` passes a column whitelist | Six snapshot fields, one of "
        "which is close to a labelled answer | `TM_PLAYER_SAFE_COLUMNS` |",
        "| `season_name` is dropped at the interim boundary | A career season list "
        "that leaks survival | `build_interim.build_asa` |",
        "| Future-dated transfers are quarantined with a named reason | 492 "
        "contract-end placeholders becoming phantom transfer events | "
        "`build_interim.build_transfermarkt` |",
        "| Window-boundary dates become intervals, not points | Treating a "
        "`01-01` stamp as a known event when its window ran to late April | "
        "`pit.resolve_event_interval` |",
        "| Population frame comes from ASA at time T | Conditioning the population "
        "on being retained in a 2026 Transfermarkt snapshot | `panel.build_spine` |",
        "| `DQ-020` sweeps every date column in every interim table | A new table "
        "or column carrying future dates that nobody remembered to check | "
        "`quality.check_no_future_dates_anywhere` |",
        "| Every lag goes through one function that asserts its row ordering | A "
        "`shift(-1)`, which produces a feature built from season T+1 and looks "
        "like a column of plausible numbers | `trajectory.lag_within_player` |",
        "| Targets are built in a separate module, from the panel, after every "
        "feature | A target reaching a feature through a shared intermediate "
        "frame | `build_model_frame.build` step 3 |",
        "| The age peak is an expanding-window estimate | A curve fitted on the "
        "finished panel handing a 2016 row a summary of its own future | "
        "`trajectory.expanding_peak_age` |",
        "| Both tables are coverage-guarded, not just the panel | A Phase 4 "
        "feature entering the model frame with no declared leakage status | "
        "`registry.audit_coverage` |",
        "",
        "## Column-level audit",
        "",
        f"{coverage['registry_entries']} declarations covering "
        f"{coverage['tables'][PREDICTION_POINTS]['columns']} panel columns and "
        f"{coverage['tables'][MODEL_FRAME]['columns']} model-frame columns; "
        f"{sum(len(t['undeclared_columns']) for t in coverage['tables'].values())} "
        "undeclared.",
        "",
        "| Column | Table | Available at prediction date | Future information possible | Safe for model | Reason |",
        "| --- | --- | :---: | :---: | :---: | --- |",
    ]
    tick = {True: "yes", False: "no"}
    for e in ALL_ENTRIES:
        L.append(f"| `{e.name}` | `{e.table}` | {tick[e.available_at_prediction_date]} | "
                 f"{tick[e.future_information_possible]} | "
                 f"{'**yes**' if e.safe_for_model else 'no'} | {e.reason} |")

    L += [
        "",
        "### Columns not safe for the model",
        "",
        "Not all of these are hazards. Most are keys, provenance or bookkeeping — "
        "but every one is named, because \"it was obviously not a feature\" is how "
        "a key ends up in a feature matrix.",
        "",
        "| Column | Usage | Why not a feature |",
        "| --- | --- | --- |",
    ]
    for e in unsafe:
        L.append(f"| `{e.name}` | {e.model_usage} | {e.reason} |")

    L += [
        "",
        "### Columns that describe the future",
        "",
        "These exist so target-side missingness can be analysed as an outcome "
        "(brief sections 12 and 46) rather than dropped, and — since Phase 4 — "
        "because a supervised project needs labels. **None may enter a feature "
        "matrix.** Phase 5 inherits that as a hard constraint, and "
        "`tests/test_model_frame.py` asserts it on the artifact.",
        "",
        "| Column | Purpose |",
        "| --- | --- |",
    ]
    for e in future:
        L.append(f"| `{e.name}` | {e.meaning} |")

    L += [
        "",
        "## Monetary-feature audit (brief section 20)",
        "",
        "Multicollinearity is not leakage, and this table is about the second. The "
        "correlation diagnostics section 19 asks for run in Phase 5 against the "
        "assembled feature matrix.",
        "",
        "| Feature | Economic meaning | Observation date | Available at prediction time | Future information possible | Derived from target | Mathematically dependent on | Safe |",
        "| --- | --- | --- | :---: | :---: | :---: | --- | :---: |",
    ]
    for e in monetary:
        deps = ", ".join(f"`{d}`" for d in e.mathematically_dependent_on) or "—"
        obs = f"`{e.observation_date_column}`" if e.observation_date_column else "—"
        L.append(f"| `{e.name}` | {e.meaning} | {obs} | "
                 f"{tick[e.available_at_prediction_date]} | "
                 f"{tick[e.future_information_possible]} | "
                 f"{tick[e.derived_from_target]} | {deps} | "
                 f"{'yes' if e.safe_for_model else 'no'} |")

    L += [
        "",
        "### Circularity hazards carried forward",
        "",
        "Named in DISCOVERY.md 8.2 and still live. These are not fixed by the "
        "point-in-time machinery, because they are not timing problems.",
        "",
        "| Hazard | Status after Phase 3 |",
        "| --- | --- |",
        "| Market value → future market value | Unresolved by construction. "
        "Transfermarkt anchors each valuation on the previous one, so a model "
        "predicting future value from current value is partly modelling "
        "Transfermarkt's updating rule. The brief's Model A / Model B split "
        "(section 21) exists for this and must be reported honestly. |",
        "| Salary → market value | **Measured.** MLS salaries are public and "
        "valuers can read them. Salary adds 0.087 R² over performance on the "
        "market-value target and 0.350 on the compensation target — the opposite "
        "of the direction the naive contamination story predicts, which relocates "
        "the problem to compensation's mechanical persistence rather than "
        "dissolving it. See `reports/salary_contamination.md`; the Phase 5 test is "
        "pre-registered. |",
        "| Transfer event → subsequent valuation | Unresolved and structural. A "
        "transfer causes a revaluation, so \"future market value\" and \"a "
        "transfer occurred\" are one economic event seen twice, not two "
        "independent targets. |",
        "| Salary → future salary | **Quantified.** Compensation is mechanically "
        "autocorrelated through contracts and options, which is why the naive "
        "previous-salary baseline is strong and must be beaten rather than "
        "reported alongside. |",
        "",
        "## What the audit does not cover",
        "",
        "- **Phase 4 features.** Per-90s, trajectory deltas and team-relative "
        "  metrics do not exist yet. Each will need a registry entry, and the "
        "  coverage guard will fail until it has one.",
        "- **Target construction.** Targets are built in Phase 4. The panel carries "
        "  observability bookkeeping only.",
        "- **Learned parameters.** Imputation values, scalers, encodings, "
        "  calibration and thresholds must be fit inside the training window. That "
        "  is a Phase 5 obligation and is not testable here.",
        "- **The comparable-player system.** A historical comparable must be chosen "
        "  on information available at T; their subsequent trajectory may be shown "
        "  but never used as a feature (brief section 36).",
        "",
    ]
    return "\n".join(L)


def output_root(cfg: Config):
    """Where the generated documents go, which is not always the repository root.

    `DATA_DICTIONARY.md` and `LEAKAGE_AUDIT.md` describe THE project's canonical
    build and are committed, so only the canonical config may write them.

    Both directions of this have now gone wrong once. Deriving the root as
    `processed/../..` broke when a config redirected the data layers, and the
    ASA-only tier wrote its audit documents into a scratch directory instead of
    the repo. Resolving the root from the package fixed that and introduced the
    opposite fault: the ASA-only tier then overwrote the committed documents
    with an ASA-only build, silently, because the run reports success either
    way. A non-default config now writes beside its own reports, and says so.
    """
    if cfg.source_path.resolve() == (project_root() / DEFAULT_CONFIG_PATH).resolve():
        return project_root()
    log.warning("non-default config (%s) -- writing %s and %s under %s instead "
                "of the repository root, which belongs to the canonical build",
                cfg.source_path.name, DATA_DICTIONARY, LEAKAGE_AUDIT,
                cfg.path("reports"))
    return cfg.path("reports")


def run(cfg: Config) -> dict:
    coverage = audit_coverage(cfg)
    root = output_root(cfg)

    (root / DATA_DICTIONARY).write_text(
        render_data_dictionary(cfg, coverage), encoding="utf-8")
    (root / LEAKAGE_AUDIT).write_text(
        render_leakage_audit(cfg, coverage), encoding="utf-8")
    (cfg.path("reports") / "feature_registry.json").write_text(
        jsonio.dumps({"coverage": coverage,
                    "entries": [asdict(e) for e in ALL_ENTRIES],
                    "banned": [{"field": n, "source": s, "reason": w}
                               for n, s, w in BANNED]},
                   ), encoding="utf-8")

    log.info("wrote %s and %s (%d entries; %s)",
             DATA_DICTIONARY, LEAKAGE_AUDIT, coverage["registry_entries"],
             ", ".join(f"{t} {v['columns']} columns"
                       for t, v in coverage["tables"].items() if v["present"]))
    if not coverage["complete"]:
        for table, v in coverage["tables"].items():
            if v["present"] and not v["complete"]:
                log.error("%s incomplete -- undeclared: %s; declared but absent: %s",
                          table, v["undeclared_columns"], v["declared_but_absent"])
        raise SystemExit(1)
    return coverage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    run(load_config(a.config))


if __name__ == "__main__":
    main()
