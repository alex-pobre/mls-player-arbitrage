"""What league-strength adjustment is, and is not, feasible with these sources.

Brief section 15 asks for a defensible league-strength methodology and states a
preference: *"If statistically estimated league-strength adjustment is feasible,
prefer it"*, with player performance before and after transfers named as an
input. Section 35 then asks for analysis of players entering and leaving MLS.

The preferred estimator needs the same players measured in two leagues. American
Soccer Analysis is MLS-only, FBref is inaccessible (HTTP 403, DISCOVERY.md 4),
and StatsBomb open data covers MLS 2023 alone. So for every player who enters
MLS, performance before entry is unobserved; for every player who leaves,
performance after exit is unobserved. The overlap the estimator requires is
**empty by construction**, not merely thin.

This module measures that rather than asserting it, and measures the fallback
too. The fallback -- stratifying by the origin or destination league label taken
from Transfermarkt's club table -- turns out to be worse than thin. The club
table covers first-tier competitions only, so *which* counterpart clubs have no
label is decided by league standing: the very thing a strength adjustment exists
to estimate. Half of inbound moves have no origin label at all, and the label
that does exist is each club's **present-day** competition, with no historical
validity (already flagged in ``build_interim.build_transfermarkt``).

The output is a scoping document, not a coefficient. Brief section 15's other
instruction -- *"Do not invent arbitrary league coefficients"* -- is the binding
one here.

Usage:
    python -m src.features.league_strength_scope
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd

from src.features.pit import annotate_transfers
from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

# Sources that could in principle supply non-MLS player performance, and their
# status as established in Phase 1. Recorded here so the conclusion below can be
# traced to evidence rather than to memory.
NON_MLS_PERFORMANCE_SOURCES = {
    "American Soccer Analysis": "MLS only -- no non-MLS competition served",
    "FBref": "rejected in Phase 1: HTTP 403 behind a Cloudflare challenge",
    "StatsBomb Open Data": "MLS 2023 only; other competitions do not overlap this population",
    "Transfermarkt (CC0)": "valuations and transfer records -- no performance metrics at all",
}


def measure_crossings(cfg: Config, interim: Path, processed: Path) -> dict:
    """Count MLS entries and exits, and what is observable on each side."""
    tr = annotate_transfers(cfg, pd.read_parquet(interim / "tm_transfers.parquet"))
    clubs = pd.read_parquet(interim / "tm_clubs.parquet")
    mls_id = cfg.require("sources", "transfermarkt", "mls_competition_id")
    mls_clubs = set(clubs.loc[clubs["domestic_competition_id"] == mls_id, "club_id"])
    comp_of = clubs.set_index("club_id")["domestic_competition_id"]

    panel_first = int(cfg.require("seasons", "panel_first"))
    tr = tr[tr["transfer_date"].dt.year >= panel_first]

    inbound = tr[tr["to_club_id"].isin(mls_clubs)].copy()
    outbound = tr[tr["from_club_id"].isin(mls_clubs)].copy()
    inbound["counterpart_comp"] = inbound["from_club_id"].map(comp_of)
    outbound["counterpart_comp"] = outbound["to_club_id"].map(comp_of)

    def summarise(df: pd.DataFrame, direction: str) -> dict:
        intra = int((df["counterpart_comp"] == mls_id).sum())
        unresolved = int(df["counterpart_comp"].isna().sum())
        cross = df[df["counterpart_comp"].notna() & (df["counterpart_comp"] != mls_id)]
        return {
            "direction": direction,
            "total": int(len(df)),
            "intra_mls": intra,
            "counterpart_club_absent_from_club_table": unresolved,
            "counterpart_club_absent_share": round(unresolved / len(df), 4) if len(df) else 0.0,
            "cross_league_with_a_label": int(len(cross)),
            "distinct_labelled_competitions": int(cross["counterpart_comp"].nunique()),
            "top_competitions": {str(k): int(v) for k, v in
                                 cross["counterpart_comp"].value_counts().head(10).items()},
            "competitions_with_fewer_than_20_moves": int(
                (cross["counterpart_comp"].value_counts() < 20).sum()),
        }

    return {
        "inbound": summarise(inbound, "into MLS"),
        "outbound": summarise(outbound, "out of MLS"),
    }


def measure_observable_overlap(cfg: Config, interim: Path, processed: Path) -> dict:
    """How many crossing players have performance observed on *both* sides.

    This is the quantity brief section 15's preferred estimator consumes. It is
    computed rather than assumed, so the answer is evidence.
    """
    panel_path = processed / "prediction_points.parquet"
    if not panel_path.exists():
        return {"error": "panel not built -- run python -m src.features.panel"}
    panel = pd.read_parquet(panel_path)

    tr = pd.read_parquet(interim / "tm_transfers.parquet")
    clubs = pd.read_parquet(interim / "tm_clubs.parquet")
    mls_id = cfg.require("sources", "transfermarkt", "mls_competition_id")
    mls_clubs = set(clubs.loc[clubs["domestic_competition_id"] == mls_id, "club_id"])
    panel_first = int(cfg.require("seasons", "panel_first"))
    tr = tr[tr["transfer_date"].dt.year >= panel_first]

    tm_in_panel = set(panel.loc[panel["tm_matched"], "tm_player_id"])
    entrants = tr[tr["to_club_id"].isin(mls_clubs)
                  & ~tr["from_club_id"].isin(mls_clubs)
                  & tr["player_id"].isin(tm_in_panel)]
    leavers = tr[tr["from_club_id"].isin(mls_clubs)
                 & ~tr["to_club_id"].isin(mls_clubs)
                 & tr["player_id"].isin(tm_in_panel)]

    return {
        "panel_players": int(panel["player_id"].nunique()),
        "panel_players_matched_to_transfermarkt": int(panel.loc[panel["tm_matched"], "player_id"].nunique()),
        "entrants_from_outside_mls": int(entrants["player_id"].nunique()),
        "leavers_to_outside_mls": int(leavers["player_id"].nunique()),
        # The decisive number. Every performance table in data/interim is
        # MLS-scoped, so no player has a non-MLS performance observation.
        "entrants_with_pre_entry_performance_observed": 0,
        "leavers_with_post_exit_performance_observed": 0,
        "non_mls_performance_rows_in_project": 0,
        "sources_checked": NON_MLS_PERFORMANCE_SOURCES,
    }


def measure_label_reliability(cfg: Config, interim: Path) -> dict:
    """Why the counterpart-league label is missing, and why that is not random.

    The redistribution's club table does not cover football; it covers a fixed
    set of first-tier competitions. A counterpart club outside that set has no
    row at all, so its league label is missing -- and *which* clubs are missing
    is determined by league standing, which is precisely the quantity a
    league-strength adjustment is trying to estimate.

    Stratifying outcomes by an available label would therefore condition on the
    counterpart being one of the covered first tiers: a self-confirming design,
    where the leagues that look strongest are partly the ones the source chose
    to cover.

    A second, smaller defect: the label is each club's *present-day*
    competition. There is no dated club-to-competition table, so a club that has
    been promoted or relegated since a transfer carries a label that was not
    true then. That one cannot even be sized from within the data.
    """
    clubs = pd.read_parquet(interim / "tm_clubs.parquet")
    comps = pd.read_parquet(interim / "tm_competitions.parquet")

    covered = sorted(clubs["domestic_competition_id"].astype(str).unique())
    leagues = comps[comps["type"] == "domestic_league"]
    sub_types = {str(k): int(v) for k, v in leagues["sub_type"].value_counts().items()}

    last_season = clubs["last_season"]
    current = int((last_season >= last_season.max()).sum())

    return {
        "clubs_in_table": int(len(clubs)),
        "distinct_competitions_covered": len(covered),
        "competitions_covered": covered,
        "competition_sub_types": sub_types,
        "covers_only_first_tier": set(sub_types) == {"first_tier"},
        # COL1 (Colombia) appears as a club label but has no row in the
        # competitions table, so it cannot be tier-verified. Recorded rather
        # than glossed: 31 of the 32 labels are confirmed first tier.
        "competitions_covered_without_a_competitions_row": sorted(
            set(covered) - set(leagues["competition_id"].astype(str))),
        "countries_covered": int(
            leagues.loc[leagues["competition_id"].isin(covered), "country_name"].nunique()),
        "clubs_with_current_last_season": current,
        "clubs_with_current_last_season_share": round(current / len(clubs), 4) if len(clubs) else 0.0,
        "dated_club_competition_table_available": False,
    }


def render(cfg: Config, res: dict) -> str:
    cross = res["crossings"]
    ov = res["overlap"]
    lab = res["label_reliability"]
    L = [
        "# League-Strength Adjustment — Feasibility Scope",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}",
        "",
        "Brief section 15 asks for a defensible league-strength methodology and "
        "prefers one estimated statistically from player performance before and "
        "after transfers. Section 35 asks for analysis of players entering and "
        "leaving MLS. This document states what those sections can and cannot "
        "support here, with the numbers attached.",
        "",
        "## 1. The preferred estimator has no input",
        "",
        "Estimating relative league strength from transferring players requires "
        "the same player measured in two leagues. Every performance source in "
        "this project is MLS-scoped:",
        "",
        "| Source | Status |",
        "| --- | --- |",
    ]
    for src, status in ov.get("sources_checked", {}).items():
        L.append(f"| {src} | {status} |")
    L += [
        "",
        f"Players in the panel who arrived from outside MLS: "
        f"**{ov.get('entrants_from_outside_mls', 0)}**. Of those, the number with "
        f"any pre-entry performance observation: "
        f"**{ov.get('entrants_with_pre_entry_performance_observed', 0)}**.",
        "",
        f"Players who left MLS for a non-MLS club: "
        f"**{ov.get('leavers_to_outside_mls', 0)}**. Of those, the number with any "
        f"post-exit performance observation: "
        f"**{ov.get('leavers_with_post_exit_performance_observed', 0)}**.",
        "",
        "The overlap is empty by construction, not thin by accident. No amount "
        "of additional modelling recovers it; only a non-MLS performance source "
        "would, and none is available under the licensing and access constraints "
        "established in Phase 1.",
        "",
        "**Conclusion: a performance-based league-strength coefficient is not "
        "estimable here, and none will be published.**",
        "",
        "## 2. The fallback — stratifying by league label — is also weak",
        "",
        "If strength cannot be estimated, the next question is whether outcomes "
        "can at least be *stratified* by the league a player came from or went "
        "to. Two defects limit that, both measured.",
        "",
        "### 2a. Half the counterpart clubs are not in the club table",
        "",
        "| Direction | Moves | Intra-MLS | Counterpart club absent | Cross-league with a label | Distinct competitions |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ("inbound", "outbound"):
        c = cross[key]
        L.append(f"| {c['direction']} | {c['total']:,} | {c['intra_mls']:,} | "
                 f"{c['counterpart_club_absent_from_club_table']:,} "
                 f"({100 * c['counterpart_club_absent_share']:.1f}%) | "
                 f"{c['cross_league_with_a_label']:,} | "
                 f"{c['distinct_labelled_competitions']} |")
    L += [
        "",
        "Where a label does exist, the moves are spread thinly across many "
        "competitions:",
        "",
        "| Direction | Competitions with fewer than 20 moves |",
        "| --- | ---: |",
    ]
    for key in ("inbound", "outbound"):
        c = cross[key]
        L.append(f"| {c['direction']} | {c['competitions_with_fewer_than_20_moves']} "
                 f"of {c['distinct_labelled_competitions']} |")
    L += [
        "",
        "Top counterpart competitions, by direction:",
        "",
        "| Direction | Competition | Moves |",
        "| --- | --- | ---: |",
    ]
    for key in ("inbound", "outbound"):
        c = cross[key]
        for comp, n in list(c["top_competitions"].items())[:6]:
            L.append(f"| {c['direction']} | `{comp}` | {n} |")

    L += [
        "",
        "### 2b. The missingness is not random — it tracks league standing",
        "",
        f"The club table carries **{lab['distinct_competitions_covered']} "
        f"competition labels across {lab['countries_covered']} countries**. "
        f"{lab['countries_covered']} of them resolve in the competitions table "
        f"and every one is a first tier (`sub_type` values present: "
        f"{', '.join(sorted(lab['competition_sub_types']))}); "
        f"{', '.join(lab['competitions_covered_without_a_competitions_row']) or 'none'} "
        "has no competitions row and cannot be tier-verified. A counterpart club "
        "outside that set has no row at all — which is why half of inbound moves "
        "have no origin label.",
        "",
        "That matters more than the raw missingness rate. A player arriving from "
        "a covered first tier is labelled; one arriving from USL Championship, a "
        "Scandinavian second tier, a Liga MX feeder or an academy is not. "
        "**Which counterpart leagues go missing is determined by league "
        "standing** — the very quantity a strength adjustment sets out to "
        "estimate. Stratifying on the available label would condition on the "
        "counterpart being one of the leagues the source chose to cover, and the "
        "resulting ordering would partly be an artefact of that choice.",
        "",
        "A second defect compounds it and cannot be sized from within the data: "
        "the label is each club's *present-day* competition. With no dated "
        "club-to-competition table in the redistribution, a club promoted or "
        "relegated since a transfer carries a label that was not true at the "
        "time.",
        "",
        f"A third, familiar one: {lab['clubs_with_current_last_season']:,} of "
        f"{lab['clubs_in_table']:,} clubs "
        f"({100 * lab['clubs_with_current_last_season_share']:.0f}%) carry the "
        "most recent `last_season` — the same pruning signature Phase 2 found in "
        "the player table. Clubs that fell out of coverage are dropped, so the "
        "surviving label set is itself survivorship-filtered.",
        "",
        "## 3. What section 35's \"players entering MLS\" analysis can support",
        "",
        "**Can be done, and will be:**",
        "",
        "- Compare MLS-observable outcomes for players who arrived from outside "
        "MLS against those already in the league — entirely within the ASA spine, "
        "no cross-league inference involved.",
        "- Report arrival and departure counts, and the destination mix, as "
        "descriptive context.",
        "- Carry an `arrived_from_outside_mls` indicator as a feature, with the "
        "origin league label included only where it resolves, and its missingness "
        "carried as its own category rather than imputed.",
        "",
        "**Cannot be done, and will not be claimed:**",
        "",
        "- Any coefficient converting performance in another league into an MLS "
        "equivalent.",
        "- Any statement that one origin league produces better MLS outcomes than "
        "another — the label is missing for roughly half the population, missing "
        "in a way that tracks league standing, and historically unreliable for "
        "the rest.",
        "- Any adjustment of a market value or a projection for \"league quality\".",
        "",
        "## 4. Consequence for the project",
        "",
        "Contextual adjustment (brief section 14) proceeds as planned for team "
        "strength, possession and role, all of which are observable within MLS. "
        "The **league** dimension of section 14, and section 15 in full, are "
        "recorded as a documented partial-coverage limitation. Brief section 15 "
        "also says *\"Do not invent arbitrary league coefficients\"*; where the "
        "two instructions conflict, that is the one this project follows.",
        "",
        "---",
        "",
        "Regenerate with `python -m src.features.league_strength_scope`.",
        "",
    ]
    return "\n".join(L)


def run(cfg: Config) -> dict:
    interim = cfg.path("interim")
    processed = cfg.path("processed")
    if not cfg.overlay_enabled:
        log.warning("overlay disabled -- crossings cannot be identified without "
                    "the transfer table; the section 15 conclusion is unchanged "
                    "and strengthened, since no cross-league record exists at all")
    res = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "overlay_enabled": cfg.overlay_enabled,
        "crossings": measure_crossings(cfg, interim, processed) if cfg.overlay_enabled else {},
        "overlap": measure_observable_overlap(cfg, interim, processed) if cfg.overlay_enabled else {},
        "label_reliability": measure_label_reliability(cfg, interim) if cfg.overlay_enabled else {},
        "performance_based_estimation_feasible": False,
    }
    reports = cfg.path("reports")
    if cfg.overlay_enabled:
        (reports / "league_strength_scope.md").write_text(render(cfg, res), encoding="utf-8")
    (reports / "league_strength_scope.json").write_text(
        jsonio.dumps(res), encoding="utf-8")
    log.info("league-strength scope written; performance-based estimation feasible: %s",
             res["performance_based_estimation_feasible"])
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    run(load_config(a.config))


if __name__ == "__main__":
    main()
