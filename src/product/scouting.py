"""The scouting layer (brief §37) — a report that recommends investigation.

Brief §37 ends with the sentence this module is built around: *"the model
recommends players for investigation. It does not replace scouting."* Every
section below is arranged so a reader cannot mistake one for the other.

The two sections that do the most work are the last two. **Scouting questions**
turn the model's uncertainty into something a human can go and resolve — if the
model cannot see contract length, that is a question for a scout rather than a
caveat for a footnote. **Data limitations** are written *per player* rather than
generically: whether this player is in his first MLS season (in which case the
change-based signals are undefined for him), whether he has a market value at
all, and how wide his own interval is. METHODOLOGY §23.4 makes that a gate
condition, because a generic limitations block is one every player shares and
therefore one no reader reads.

No number here is displayed without its uncertainty, and the sale likelihood is
a decile rather than a percentage — §17.3, because Phase 5 measured the
classifier's Brier skill at +0.041 and the number attached to the ordering is
not a probability.

Usage:
    python -m src.product.scouting
"""

from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from src.evaluation import opportunity
from src.product import comparables, explain
from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

TARGET = "target_log_mv_t2"


def _money(value, symbol="$"):
    return None if pd.isna(value) else f"{symbol}{float(value):,.0f}"


def _decile(series: pd.Series, value) -> int | None:
    """A rank expressed in tenths. Never a probability -- §17.3."""
    if pd.isna(value):
        return None
    return int(min(10, 1 + int(10 * (series < value).mean())))


def scouting_questions(row: pd.Series, first_season: bool) -> list[str]:
    """What a human should go and find out, derived from this player's own gaps.

    Every entry is something the model demonstrably cannot see and a scout
    demonstrably can. Generic questions would be advice; these are handoffs.
    """
    questions = [
        "What is his contract situation — length, option years, and release "
        "terms? This project has no contract data at all, and §20.6 ranks it as "
        "the single most likely thing to change the model's compensation "
        "reading for any individual player.",
        "Is his minutes profile a judgement or an injury record? The model sees "
        "minutes and cannot see why they moved, so a rising or falling role is "
        "ambiguous to it and unambiguous to anyone who watched the season.",
    ]
    if first_season:
        questions.append(
            "What did he do BEFORE MLS? He is in his first observed MLS season, "
            "so every change-based signal in this system is undefined for him "
            "and his trajectory here starts from nothing.")
    minutes_share = pd.to_numeric(pd.Series([row.get("minutes_share_of_available")]),
                                  errors="coerce").iloc[0]
    if pd.notna(minutes_share) and minutes_share < 0.5:
        questions.append(
            f"He played {100 * minutes_share:.0f}% of available minutes. Is he "
            f"a rotation player, a late arrival, or returning from injury? "
            f"Per-90 rates on limited minutes are noisy and the model does not "
            f"discount them as much as a scout would.")
    if pd.isna(row.get("market_value_eur")):
        questions.append(
            "No external valuation exists for him. Is that because he is "
            "genuinely unrated, or because the data source does not cover him? "
            "The model cannot distinguish those and they mean opposite things.")
    questions.append(
        "Does the on-ball profile match what you see? ASA's goals-added is the "
        "broadest measure available here and it is thin for defensive and "
        "progressive actions — §20.6's largest named data gap.")
    return questions


def data_limitations(row: pd.Series, first_season: bool,
                     interval_multiple) -> list[str]:
    """What the model does not know about THIS player. §23.4."""
    out = []
    if first_season:
        out.append(
            "**First observed MLS season.** Trajectory and playing-time-growth "
            "signals are undefined for him — they difference against a previous "
            "season he does not have. Phase 6b's null verdicts for those signals "
            "describe the other 78% of the population, not him.")
    if pd.isna(row.get("market_value_eur")):
        out.append(
            "**No external market valuation.** Three of the five Opportunity "
            "Score components need one, so he is scored on the reduced "
            "formulation and is not comparable to players who carry the full "
            "score.")
    if interval_multiple is not None and np.isfinite(interval_multiple):
        out.append(
            f"**His own 90% interval spans a factor of {interval_multiple:.1f}.** "
            f"That is the model's honest uncertainty for him specifically, and "
            f"it is wider than the population median where the factor exceeds "
            f"about 12.")
    out.append(
        "**No contract, injury, or roster-designation data exists in this "
        "project.** A salary that looks anomalous may be a contract year, a "
        "minutes drop may be a hamstring, and a low budget charge may be a U22 "
        "slot. The model sees none of these.")
    out.append(
        "**The evaluation behind this ranking has a high detection floor.** An "
        "edge smaller than 0.54 log points of market-value growth over simply "
        "picking cheap players would not have been distinguishable from zero. "
        "This report is a prompt to investigate, not evidence that the ranking "
        "beats a budget rule.")
    return out


def build_report(cfg: Config, panel: pd.DataFrame, season_rows: pd.DataFrame,
                 row: pd.Series, shap_block: dict | None) -> dict:
    """One player's §37 report."""
    first_season = bool(pd.notna(row.get("is_first_observed_season"))
                        and row.get("is_first_observed_season"))
    interval_multiple = row.get("mv_interval_multiple_90")
    sale_scores = pd.to_numeric(season_rows["score_sale_t2"], errors="coerce")

    low, high = row.get("mv_interval_low_90"), row.get("mv_interval_high_90")
    projected = row.get("pred_log_mv_t2")

    report = {
        "player": {
            "name": row.get("player_name"),
            "age": comparables.to_number(row.get("age_at_league_year_end")),
            "position": row.get("general_position"),
            "season": int(row["season"]),
            "prediction_date": str(row.get("prediction_date")),
        },
        "current_profile": {
            "minutes": comparables.to_number(row.get("minutes_played"), 0),
            "share_of_available_minutes": comparables.to_number(
                row.get("minutes_share_of_available"), 3),
            "goals_added_per_90": comparables.to_number(row.get("ga_total_p90"), 3),
            "xg_plus_xa_per_90": comparables.to_number(row.get("xgoals_plus_xassists_p90"), 3),
            "compensation": _money(row.get("guaranteed_compensation")),
            "market_value": _money(row.get("market_value_eur"), "€"),
            "first_mls_season": first_season,
        },
        "model": {
            "projected_market_value_t2": (
                _money(np.expm1(projected), "€") if pd.notna(projected) else None),
            "projected_90_interval": (
                f"{_money(np.expm1(low), '€')} – {_money(np.expm1(high), '€')}"
                if pd.notna(low) and pd.notna(high) else None),
            "interval_spans_a_factor_of": comparables.to_number(interval_multiple, 1),
            # §17.3: a decile, never a percentage.
            "sale_likelihood_decile": _decile(sale_scores, row.get("score_sale_t2")),
            "opportunity_score_percentile": comparables.to_number(
                100 * row.get("opportunity_score"), 0)
            if pd.notna(row.get("opportunity_score")) else None,
            "opportunity_score_note": (
                "An ORDERING, not an expectation. It is a weighted mean of "
                "within-season ranks and is not denominated in currency. Its "
                "top-20 overlap under a change of component weights is 0.38, so "
                "his position in it is sensitive to a choice an analyst made."),
        },
        "scouting_questions": scouting_questions(row, first_season),
        "data_limitations": data_limitations(row, first_season, interval_multiple),
        "closing": ("This report recommends a player for investigation. It does "
                    "not replace scouting, and nothing in it should be read as "
                    "a valuation."),
    }

    if shap_block:
        report["explanation"] = explain.explain_player(shap_block, row["player_id"])
    report["comparables"] = comparables.find(
        cfg, panel, row["player_id"], int(row["season"]))
    return report



def build_all(cfg: Config, panel: pd.DataFrame, frame: pd.DataFrame,
              season: int | None = None) -> dict:
    """Reports for the top-ranked players of the most recent scored season."""
    size = int(cfg.require("evaluation", "product", "shortlist_size"))

    # The product layer sits on the Opportunity Score, so it inherits the
    # score's refusal rather than working around it. Reached under the ASA-only
    # tier, where four of the five components have no source column.
    refusal = opportunity.refusals(cfg, panel)
    if refusal["refused"]:
        return {"generated_at": dt.datetime.now(dt.timezone.utc)
                .isoformat(timespec="seconds"),
                "refused": True, **refusal, "reports": []}

    scored = panel[panel["scored_fold"].astype(bool)]
    season = season or int(scored["season"].max())
    season_rows = scored[scored["season"] == season].copy()

    ranked = season_rows.sort_values("opportunity_score", ascending=False)
    shortlist = ranked[ranked["opportunity_score"].notna()].head(size)

    shap_block = explain.contributions_for_season(cfg, frame, TARGET, season)
    if shap_block is None:
        log.warning("no SHAP contributions available for %d", season)

    reports = [build_report(cfg, panel, season_rows, row, shap_block)
               for _, row in shortlist.iterrows()]
    unscoreable = int(season_rows["opportunity_score"].isna().sum())
    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "season": season,
        "shortlist_size": len(reports),
        "population": int(len(season_rows)),
        # §23.3: a row the model cannot score is reported, not omitted, because
        # omission is a selection the reader cannot see.
        "unscoreable_players": unscoreable,
        "unscoreable_note": (
            f"{unscoreable} of {len(season_rows)} players in this season could "
            f"not be scored by the full Opportunity Score, because three of its "
            f"five components need an external market valuation. They are absent "
            f"from this shortlist by data availability, not by assessment."),
        "reports": reports,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--season", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)

    scored_path = cfg.path("processed") / "opportunity_scores.parquet"
    if not scored_path.exists():
        raise SystemExit("run `python -m src.evaluation.opportunity` first")

    out = build_all(cfg, pd.read_parquet(scored_path),
                    pd.read_parquet(cfg.path("processed") / "model_frame.parquet"),
                    a.season)
    jsonio.write(out, cfg.path("reports") / "scouting_reports.json")

    if out.get("refused"):
        log.warning("NO SCOUTING REPORTS -- %s", out["why"])
        log.warning("  missing components: %s", ", ".join(out["missing_components"]))
        log.warning("  %s", out["what_this_tier_is_for"])
        for line in out["what_it_still_produces"]:
            log.warning("    still produced: %s", line)
        return
    log.info("wrote %s: %d reports for season %d (%d players unscoreable)",
             cfg.path("reports") / "scouting_reports.json", out["shortlist_size"],
             out["season"], out["unscoreable_players"])
    for report in out["reports"][:5]:
        player = report["player"]
        model = report["model"]
        log.info("  %-24s %s %s  proj %s  interval %s  sale decile %s",
                 player["name"], player["position"], player["age"],
                 model["projected_market_value_t2"],
                 model["projected_90_interval"],
                 model["sale_likelihood_decile"])


if __name__ == "__main__":
    main()
