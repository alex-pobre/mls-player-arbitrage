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

from src.utils.config import Config, load_config, project_root
from src.utils.logging import get_logger

log = get_logger(__name__)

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


# Recurring reasons, named once so the same judgement reads identically
# everywhere it applies.
R_ASOF = ("Joined as-of against the prediction date; the observation's own date "
          "and staleness travel with it and are asserted non-negative in tests.")
R_SEASON_COMPLETE = ("Season T aggregate, complete before the 1 February T+1 "
                     "prediction date. Would be unsafe under a mid-season "
                     "prediction convention.")
R_STATIC = "Player attribute, stable and knowable well before the prediction date."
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


def audit_coverage(cfg: Config) -> dict:
    """Every panel column must have a registry entry, and vice versa.

    The guard that keeps this document honest. A new column with no declared
    leakage status fails here rather than silently entering the panel with no
    audit trail.
    """
    panel = pd.read_parquet(cfg.path("processed") / "prediction_points.parquet")
    declared = {e.name for e in REGISTRY}
    actual = set(panel.columns)
    return {
        "panel_columns": len(actual),
        "registry_entries": len(REGISTRY),
        "undeclared_columns": sorted(actual - declared),
        "declared_but_absent": sorted(declared - actual),
        "complete": not (actual - declared) and not (declared - actual),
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
        f"Panel: `data/processed/prediction_points.parquet`, "
        f"{coverage['panel_columns']} columns, all declared.",
        "",
        "The unit is one **prediction point**: a player, a feature season T, and a "
        "prediction date of 1 February of T+1. Every value in the row was knowable "
        "on that date unless the Usage column says otherwise.",
        "",
        "| Column | Source | Transformation | Meaning | Usage |",
        "| --- | --- | --- | --- | --- |",
    ]
    for e in REGISTRY:
        L.append(f"| `{e.name}` | {e.source} | {e.transformation} | {e.meaning} | "
                 f"{e.model_usage} |")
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
    monetary = [e for e in REGISTRY if e.monetary]
    unsafe = [e for e in REGISTRY if not e.safe_for_model]
    future = [e for e in REGISTRY if e.future_information_possible]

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
        "",
        "## Column-level audit",
        "",
        f"{coverage['registry_entries']} declarations covering "
        f"{coverage['panel_columns']} panel columns; "
        f"{len(coverage['undeclared_columns'])} undeclared.",
        "",
        "| Column | Available at prediction date | Future information possible | Safe for model | Reason |",
        "| --- | :---: | :---: | :---: | --- |",
    ]
    tick = {True: "yes", False: "no"}
    for e in REGISTRY:
        L.append(f"| `{e.name}` | {tick[e.available_at_prediction_date]} | "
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
        "(brief sections 12 and 46) rather than dropped. **None may enter a "
        "feature matrix**, and Phase 4 inherits that as a hard constraint.",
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
        L.append(f"| `{e.name}` | {e.meaning} | `{e.observation_date_column}` | "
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


def run(cfg: Config) -> dict:
    coverage = audit_coverage(cfg)
    # Repository root, resolved from the package rather than from a data path.
    # Deriving it as processed/../.. broke as soon as a config redirected the
    # data layers: the ASA-only tier ran with paths under asa_only_run/ and
    # overwrote the primary build's audit documents at the repo root.
    root = project_root()

    (root / DATA_DICTIONARY).write_text(
        render_data_dictionary(cfg, coverage), encoding="utf-8")
    (root / LEAKAGE_AUDIT).write_text(
        render_leakage_audit(cfg, coverage), encoding="utf-8")
    (cfg.path("reports") / "feature_registry.json").write_text(
        json.dumps({"coverage": coverage,
                    "entries": [asdict(e) for e in REGISTRY],
                    "banned": [{"field": n, "source": s, "reason": w}
                               for n, s, w in BANNED]},
                   indent=2, default=str), encoding="utf-8")

    log.info("wrote %s and %s (%d entries, %d panel columns)",
             DATA_DICTIONARY, LEAKAGE_AUDIT,
             coverage["registry_entries"], coverage["panel_columns"])
    if not coverage["complete"]:
        log.error("registry incomplete -- undeclared: %s; declared but absent: %s",
                  coverage["undeclared_columns"], coverage["declared_but_absent"])
        raise SystemExit(1)
    return coverage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    run(load_config(a.config))


if __name__ == "__main__":
    main()
