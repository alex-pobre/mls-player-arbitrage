"""MLS roster-status proxies, derived only from observable fields.

Phase 1 recorded a contradiction that this module resolves. DISCOVERY.md
section 6 proposed deriving ``u22_eligible`` from *"age + contract timing"*,
while section 7.1 bans ``contract_expiration_date`` (a present-day snapshot)
and section 6 itself states contract history is unavailable. A field cannot be
derived from an input the project has forbidden itself.

Both proxies below are therefore rebuilt from inputs that exist and are dated:

``u22_slot_eligible_estimated``
    The published rule requires a player to be 22 or younger in his first year
    eligible to play in MLS, signing his **first MLS contract**. Age is
    observable from ASA's birth date. The first-contract condition is
    approximated by *the first season in which the player appears in the ASA
    performance data, considering only seasons at or before the prediction
    date*. That is a backward-looking quantity, so it is legitimate; the field
    the project banned is ASA's forward-looking career-season list
    (DISCOVERY.md 7.2), which is a different thing and is not used here.

``comp_above_max_budget_charge_estimated``
    Guaranteed compensation above the season's **published Maximum Salary
    Budget Charge** — a league figure transcribed into configuration with a
    named source per season, not a quantile of our own salary distribution.

    **This is a compensation tier. It is not Designated Player status, and the
    field is named so that nothing downstream can read it as one.** It was
    called ``is_high_earner_estimated`` through Phase 3; the Phase 3 gate found
    that name too easy to promote in a sentence, because "high earner" invites
    the reader to supply the league's own word for a high earner. The name now
    says exactly what the arithmetic did: compensation above the maximum budget
    charge.

    The distinction is measured, not asserted. Targeted Allocation Money buys a
    player's budget charge below the maximum, and guaranteed compensation is not
    a budget charge — so the flag over-identifies, and by a lot:
    :func:`validate_above_max_budget_charge` reports **236 of 277 club-seasons
    (85%) carrying more than the three Designated Players MLS permits**. A flag
    that fires three times too often at club level is a tier, and using it as a
    designation would misdescribe five sixths of the clubs in the panel.

Neither field is a roster designation. Both carry the ``_estimated`` suffix
wherever they appear, per brief section 16 and section 45.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from src.utils.config import Config
from src.utils.logging import get_logger
from src.utils.naming import normalize_name

log = get_logger(__name__)


def age_at(birth_date: pd.Series, when: pd.Series) -> pd.Series:
    """Fractional age in years at a given date, to two decimals.

    For modelling features, where the continuous value is what matters. Rules
    that speak of a player "being 22" mean completed years -- use
    :func:`completed_age_at` for those.
    """
    return ((pd.to_datetime(when) - pd.to_datetime(birth_date)).dt.days / 365.25).round(2)


def completed_age_at(birth_date: pd.Series, when: pd.Series) -> pd.Series:
    """Completed years of age at a given date -- how a person states their age.

    The distinction is load-bearing for the U22 rule. A player born 15 January
    2001 has a fractional age of 22.96 on 31 December 2023 but *is* 22 years
    old: he turns 23 the following January. Testing the fractional value
    against 22 would exclude everyone born before 31 December of the qualifying
    year, silently shrinking the eligible group to almost nobody.
    """
    b = pd.to_datetime(birth_date)
    w = pd.to_datetime(when)
    years = w.dt.year - b.dt.year
    before_birthday = (w.dt.month < b.dt.month) | (
        (w.dt.month == b.dt.month) & (w.dt.day < b.dt.day))
    return (years - before_birthday.astype("Int64")).astype("Float64")


def first_observed_season(performance: pd.DataFrame) -> pd.Series:
    """First season each player appears in the ASA performance data.

    Backward-looking by construction when the caller has already restricted
    ``performance`` to seasons at or before the prediction date. Indexed by
    ``player_id``.
    """
    return performance.groupby("player_id")["season"].min()


def derive_u22_eligible(
    cfg: Config,
    panel: pd.DataFrame,
    first_season_by_player: pd.Series,
) -> pd.Series:
    """``u22_slot_eligible_estimated`` for each panel row.

    ``NA`` for seasons before the U22 Initiative existed — the concept did not
    apply, which is different from a player failing to qualify.
    """
    rules = cfg.require("roster_rules", "u22_initiative")
    first_year = int(rules["first_season"])
    max_age = float(rules["max_age_at_first_season"])
    md = str(rules["age_reference_month_day"])

    league_year_end = pd.to_datetime(panel["season"].astype(str) + "-" + md)
    # Completed years, not the fractional age: the published rule says "22
    # years old or younger in the League Year", which is how a person states
    # their age. See completed_age_at.
    age_in_league_year = completed_age_at(panel["birth_date"], league_year_end)
    is_first_mls_season = (
        panel["season"] == panel["player_id"].map(first_season_by_player)
    )

    eligible = (
        (panel["season"] >= first_year)
        & (age_in_league_year <= max_age)
        & is_first_mls_season
    )
    out = eligible.astype("boolean")
    out[panel["season"] < first_year] = pd.NA
    out[panel["birth_date"].isna()] = pd.NA
    return out


def derive_above_max_budget_charge(cfg: Config, panel: pd.DataFrame) -> pd.Series:
    """``comp_above_max_budget_charge_estimated``: compensation above the season's max charge.

    ``NA`` where the season has no published maximum charge in configuration,
    or where no compensation observation was available at the prediction date.
    Deliberately no interpolation: an unsourced season stays unsourced.
    """
    charges = {int(k): float(v)
               for k, v in cfg.require("roster_rules", "max_salary_budget_charge").items()}
    threshold = panel["season"].map(charges)
    comp = panel["guaranteed_compensation"]
    out = (comp > threshold).astype("boolean")
    out[threshold.isna() | comp.isna()] = pd.NA
    return out


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------

def validate_above_max_budget_charge(cfg: Config, panel: pd.DataFrame) -> dict:
    """Two-sided validation of ``comp_above_max_budget_charge_estimated``.

    **Recall** against a hand-checked list of Designated Players whose status
    in a named season is public record. A DP earns above the maximum budget
    charge by definition, so every one of them must be flagged; a miss means
    the threshold, the compensation join or the season mapping is wrong.

    **Over-identification** against the league's limit of three Designated
    Players per club. Club-seasons with more than three flagged players are not
    an error in the data — they are the measurable size of the gap between
    "earns more than the maximum charge" and "occupies a DP slot", which
    Targeted Allocation Money creates. Reporting it is what keeps the
    ``_estimated`` label honest rather than decorative.
    """
    known = cfg.get("roster_rules", "known_designated_players", default=[]) or []
    limit = int(cfg.require("roster_rules", "max_designated_players_per_club"))

    lookup = panel.copy()
    lookup["norm_name"] = lookup["player_name"].map(lambda s: normalize_name(str(s)))

    recall_rows = []
    for entry in known:
        target = normalize_name(str(entry["name"]))
        season = int(entry["season"])
        hit = lookup[(lookup["norm_name"] == target) & (lookup["season"] == season)]
        if hit.empty:
            recall_rows.append({
                "name": entry["name"], "season": season, "club": entry.get("club"),
                "found_in_panel": False, "flagged": None,
                "guaranteed_compensation": None, "max_charge": None,
                "passed": False, "note": "player-season not present in the panel",
            })
            continue
        row = hit.iloc[0]
        flagged = row["comp_above_max_budget_charge_estimated"]
        recall_rows.append({
            "name": entry["name"], "season": season, "club": entry.get("club"),
            "found_in_panel": True,
            "flagged": None if pd.isna(flagged) else bool(flagged),
            "guaranteed_compensation": (None if pd.isna(row["guaranteed_compensation"])
                                        else float(row["guaranteed_compensation"])),
            "max_charge": float(cfg.require("roster_rules", "max_salary_budget_charge")
                                .get(season, float("nan"))),
            # A missing compensation observation is a failure, not a pass: the
            # check exists to prove the flag fires, and it cannot fire on NA.
            "passed": bool(flagged is not pd.NA and bool(flagged)),
            "note": "" if pd.notna(flagged) else "no compensation observed at the prediction date",
        })

    found = [r for r in recall_rows if r["found_in_panel"]]
    recall = (sum(r["passed"] for r in found) / len(found)) if found else 0.0

    # Over-identification: flagged players per club-season.
    flagged_panel = panel[panel["comp_above_max_budget_charge_estimated"].fillna(False).astype(bool)]
    per_club = (flagged_panel[flagged_panel["team_id"].notna()]
                .groupby(["season", "team_id"]).size())
    over = per_club[per_club > limit]

    return {
        "known_dp_checks": recall_rows,
        "known_dp_found_in_panel": len(found),
        "known_dp_recall": round(recall, 4),
        "flagged_player_seasons": int(len(flagged_panel)),
        "club_seasons_evaluated": int(len(per_club)),
        "club_seasons_over_dp_limit": int(len(over)),
        "club_seasons_over_dp_limit_share": (round(len(over) / len(per_club), 4)
                                             if len(per_club) else 0.0),
        "max_flagged_in_one_club_season": int(per_club.max()) if len(per_club) else 0,
        "dp_limit": limit,
        "flagged_by_season": {int(s): int(n) for s, n in
                              flagged_panel.groupby("season").size().items()},
    }


def validate_u22(cfg: Config, panel: pd.DataFrame) -> dict:
    """Descriptive validation of ``u22_slot_eligible_estimated``.

    There is no public per-player list of U22 slot occupancy to check against,
    so this reports the shape of the derived flag instead of claiming an
    accuracy figure: counts per season, the age distribution of flagged
    players, and how many flagged players are simultaneously flagged as high
    earners (which should be none, since a U22 slot and a DP slot are mutually
    exclusive).
    """
    rules = cfg.require("roster_rules", "u22_initiative")
    first_year = int(rules["first_season"])
    applicable = panel[panel["season"] >= first_year]
    flagged = applicable[applicable["u22_slot_eligible_estimated"].fillna(False).astype(bool)]

    contradiction = flagged[flagged["comp_above_max_budget_charge_estimated"].fillna(False).astype(bool)]
    return {
        "first_applicable_season": first_year,
        "applicable_player_seasons": int(len(applicable)),
        "flagged_player_seasons": int(len(flagged)),
        "flagged_by_season": {int(s): int(n) for s, n in
                              flagged.groupby("season").size().items()},
        "age_at_league_year_end": {
            "min": float(flagged["age_at_league_year_end"].min()) if len(flagged) else None,
            "median": float(flagged["age_at_league_year_end"].median()) if len(flagged) else None,
            "max": float(flagged["age_at_league_year_end"].max()) if len(flagged) else None,
        },
        "flagged_and_above_max_budget_charge": int(len(contradiction)),
        "flagged_and_above_max_budget_charge_names": sorted(
            contradiction["player_name"].astype(str).tolist())[:10],
    }
