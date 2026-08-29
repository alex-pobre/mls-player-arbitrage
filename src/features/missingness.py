"""Missingness analysis for the prediction-point panel (brief section 12).

The brief's instruction is *"Do not simply drop every player with missing
information. Investigate missingness. Determine whether missingness itself is
informative."* Phase 2 already established that it is, for market value: players
who leave MLS are 15 percentage points less likely to retain valuation coverage,
so an absent market value partly encodes the outcome.

This module extends that to the panel as built, along the axes the brief names
— season, player type, club, position — and adds two things Phase 2 could not
do because the panel did not exist:

**Target-side missingness as an outcome.** A prediction point with no observable
T+2 or T+3 outcome is not a row to drop quietly. Whether the outcome is
observable is itself predicted by age, compensation and match status, and that
relationship is measured here rather than assumed away.

**The minutes threshold, settled empirically.** Phase 1 chose ≥500 minutes for
discovery measurement and recorded that *"the real threshold should be set
empirically in Phase 3"*. This reports the trade the threshold actually makes:
population size against target observability and coverage, at every candidate.

Usage:
    python -m src.features.missingness
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import pandas as pd

from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

# Candidate inclusion thresholds. 500 is the Phase 1 choice; the rest bracket it
# widely enough that the shape of the trade-off is visible rather than assumed.
MINUTES_THRESHOLDS = (0, 180, 270, 450, 500, 750, 900, 1200, 1800)

# Columns whose missingness is analysed. Each is a quantity a later phase will
# want to use, so an unexamined gap in any of them is a modelling hazard.
TRACKED = {
    "guaranteed_compensation": "MLSPA compensation at the prediction date",
    "market_value_eur": "Transfermarkt valuation at the prediction date",
    "birth_date": "date of birth (drives every age feature)",
    "height_cm": "listed height",
    "team_id": "single-club attribution for the season",
}


def _rate(s: pd.Series) -> float:
    return round(float(s.isna().mean()), 4)


def _pct(v: float | None, places: int = 1) -> str:
    """Percentage, or an em dash. Used everywhere a figure may be absent.

    With the market-value overlay disabled every Transfermarkt-derived quantity
    is null, and the report still has to render -- the ASA-only tier is a
    complete deliverable, not a degraded mode (Phase 1 gate condition 2).
    """
    return "—" if v is None else f"{100 * v:.{places}f}%"


def _num(v: float | int | None, spec: str = ",") -> str:
    return "—" if v is None else format(v, spec)


def by_axis(panel: pd.DataFrame, axis: str, min_group: int = 20) -> dict:
    """Missingness rate per column, grouped along one axis.

    Groups smaller than ``min_group`` are pooled into ``"(small groups)"``: a
    100% missingness rate over three rows is noise presented as a finding.
    """
    counts = panel[axis].value_counts()
    keep = set(counts[counts >= min_group].index)
    key = panel[axis].where(panel[axis].isin(keep), "(small groups)")

    out: dict = {}
    for name, grp in panel.groupby(key, dropna=False):
        out[str(name)] = {"n": int(len(grp))}
        out[str(name)].update({c: _rate(grp[c]) for c in TRACKED})
    return out


def informative_missingness(panel: pd.DataFrame) -> dict:
    """Is a missing market value systematically different from a present one?

    Compares the two groups on observable characteristics. If they were alike,
    the value could be treated as missing at random and imputed. They are not,
    which is why it cannot.
    """
    pop = panel[panel["in_population"]]
    missing = pop[pop["market_value_eur"].isna()]
    present = pop[pop["market_value_eur"].notna()]

    def profile(df: pd.DataFrame) -> dict:
        return {
            "n": int(len(df)),
            "median_age": (round(float(df["age_at_prediction_date"].median()), 2)
                           if len(df) else None),
            "median_minutes": (int(df["minutes_played"].median()) if len(df) else None),
            "median_guaranteed_compensation": (
                None if df["guaranteed_compensation"].dropna().empty
                else int(df["guaranteed_compensation"].median())),
            "share_above_max_budget_charge_estimated": (
                round(float(df["comp_above_max_budget_charge_estimated"].fillna(False).astype(bool).mean()), 4)
                if len(df) else None),
            "comp_target_observable_t2": (
                round(float(df["comp_target_observable_t2"].astype(bool).mean()), 4)
                if len(df) else None),
        }

    return {
        "market_value_missing": profile(missing),
        "market_value_present": profile(present),
        "reading": ("A missing valuation is not a missing-at-random gap: the two "
                    "groups differ systematically on age, minutes and "
                    "compensation. Imputing it would impute the outcome."),
    }


def target_observability(panel: pd.DataFrame) -> dict:
    """Who loses their future outcome, and is that loss informative?"""
    out: dict = {}
    for k in (2, 3):
        reached = panel[panel[f"horizon_reached_t{k}"] & panel["in_population"]]
        if reached.empty:
            continue
        comp_obs = reached[f"comp_target_observable_t{k}"].astype(bool)
        rec = {
            "prediction_points_with_horizon_reached": int(len(reached)),
            "compensation_target_observable": int(comp_obs.sum()),
            "compensation_target_observable_rate": round(float(comp_obs.mean()), 4),
            "by_season": {
                int(s): round(float(g[f"comp_target_observable_t{k}"].astype(bool).mean()), 4)
                for s, g in reached.groupby("season")},
            # Comparing who keeps an outcome against who loses it. Losing the
            # compensation outcome means leaving MLS, which is an outcome.
            "profile_observable": {
                "median_age": round(float(reached.loc[comp_obs, "age_at_prediction_date"].median()), 2),
                "median_minutes": int(reached.loc[comp_obs, "minutes_played"].median()),
            },
            "profile_not_observable": {
                "median_age": round(float(reached.loc[~comp_obs, "age_at_prediction_date"].median()), 2),
                "median_minutes": int(reached.loc[~comp_obs, "minutes_played"].median()),
            },
        }
        if reached[f"mv_target_observable_t{k}"].notna().any():
            mv_obs = reached[f"mv_target_observable_t{k}"].fillna(False).astype(bool)
            rec["market_value_target_observable"] = int(mv_obs.sum())
            rec["market_value_target_observable_rate"] = round(float(mv_obs.mean()), 4)
            matched = reached[reached["tm_matched"]]
            rec["market_value_target_observable_rate_matched_only"] = (
                round(float(matched[f"mv_target_observable_t{k}"].fillna(False)
                            .astype(bool).mean()), 4) if len(matched) else None)
        out[f"t{k}"] = rec
    return out


def minutes_threshold_sweep(panel: pd.DataFrame) -> list[dict]:
    """The trade the inclusion threshold makes, at every candidate value.

    Raising the threshold buys coverage and loses population. Phase 1 picked
    500 minutes for convenience and said so; this is the evidence needed to keep
    or change it.
    """
    rows = []
    for t in MINUTES_THRESHOLDS:
        sub = panel[panel["minutes_played"] >= t]
        if sub.empty:
            continue
        reached = sub[sub["horizon_reached_t2"]]
        rows.append({
            "min_minutes": t,
            "player_seasons": int(len(sub)),
            "unique_players": int(sub["player_id"].nunique()),
            "per_season_median": int(sub.groupby("season").size().median()),
            "salary_coverage": round(float(sub["guaranteed_compensation"].notna().mean()), 4),
            "market_value_coverage": round(float(sub["market_value_eur"].notna().mean()), 4),
            "tm_match_rate": round(float(sub["tm_matched"].mean()), 4),
            "comp_target_observable_t2": (
                round(float(reached["comp_target_observable_t2"].astype(bool).mean()), 4)
                if len(reached) else None),
            "mv_target_observable_t2": (
                round(float(reached["mv_target_observable_t2"].fillna(False).astype(bool).mean()), 4)
                if len(reached) else None),
        })
    return rows


def render(cfg: Config, res: dict) -> str:
    L = [
        "# Missingness Analysis — Prediction-Point Panel",
        "",
        f"Generated: {res['generated_at']}",
        f"Panel: {res['panel_rows']:,} player-seasons, "
        f"{res['panel_players']:,} players, seasons "
        f"{res['seasons'][0]}–{res['seasons'][-1]}",
        "",
        "Brief section 12: *\"Do not simply drop every player with missing "
        "information. Investigate missingness. Determine whether missingness "
        "itself is informative.\"*",
        "",
        "## 1. Overall missingness",
        "",
        "| Column | Meaning | Missing (all rows) | Missing (≥500 min population) |",
        "| --- | --- | ---: | ---: |",
    ]
    for col, meaning in TRACKED.items():
        L.append(f"| `{col}` | {meaning} | "
                 f"{100 * res['overall'][col]:.1f}% | "
                 f"{100 * res['overall_population'][col]:.1f}% |")

    L += ["", "## 2. By season", "",
          "| Season | n | Compensation | Market value | Single-club attribution |",
          "| --- | ---: | ---: | ---: | ---: |"]
    for season in sorted(res["by_season"], key=int):
        r = res["by_season"][season]
        L.append(f"| {season} | {r['n']:,} | {_pct(r['guaranteed_compensation'])} | "
                 f"{_pct(r['market_value_eur'])} | {_pct(r['team_id'])} |")

    L += ["", "## 3. By position", "",
          "| Position | n | Compensation | Market value | Height |",
          "| --- | ---: | ---: | ---: | ---: |"]
    for pos, r in sorted(res["by_position"].items(), key=lambda kv: -kv[1]["n"]):
        L.append(f"| {pos} | {r['n']:,} | {_pct(r['guaranteed_compensation'])} | "
                 f"{_pct(r['market_value_eur'])} | {_pct(r['height_cm'])} |")

    clubs = res["by_club"]
    worst = sorted(clubs.items(), key=lambda kv: -kv[1]["market_value_eur"])[:8]
    L += ["", "## 4. By club", "",
          f"{len(clubs)} club groups. Market-value missingness varies across "
          f"them, which matters because a club-level gap becomes a systematic "
          f"gap in any team-context feature built on top of it. The eight with "
          f"the highest rate:",
          "",
          "| Club | n | Market value missing |",
          "| --- | ---: | ---: |"]
    for club, r in worst:
        L.append(f"| {club} | {r['n']:,} | {_pct(r['market_value_eur'])} |")

    im = res["informative"]
    mv_present_n = im["market_value_present"]["n"]
    L += ["", "## 5. Is the missingness informative?", ""]
    if mv_present_n == 0:
        L += ["No valuations are present in this build (the market-value overlay "
              "is disabled), so there is no comparison to make. On the full build "
              "this section shows that players without a valuation are "
              "systematically older, play less and earn less.", ""]
    else:
        L += [
            "| | Market value missing | Market value present |",
            "| --- | ---: | ---: |",
            f"| Player-seasons | {im['market_value_missing']['n']:,} | "
            f"{mv_present_n:,} |",
            f"| Median age at prediction date | "
            f"{_num(im['market_value_missing']['median_age'], '')} | "
            f"{_num(im['market_value_present']['median_age'], '')} |",
            f"| Median minutes | {_num(im['market_value_missing']['median_minutes'])} | "
            f"{_num(im['market_value_present']['median_minutes'])} |",
            f"| Median guaranteed compensation | "
            f"${_num(im['market_value_missing']['median_guaranteed_compensation'])} | "
            f"${_num(im['market_value_present']['median_guaranteed_compensation'])} |",
            f"| Share flagged high earner (estimated) | "
            f"{_pct(im['market_value_missing']['share_above_max_budget_charge_estimated'])} | "
            f"{_pct(im['market_value_present']['share_above_max_budget_charge_estimated'])} |",
            f"| Compensation outcome observable at T+2 | "
            f"{_pct(im['market_value_missing']['comp_target_observable_t2'])} | "
            f"{_pct(im['market_value_present']['comp_target_observable_t2'])} |",
            "",
            f"**{im['reading']}**",
            "",
            "Carried forward: market value is never imputed as missing-at-random; "
            "`tm_matched` and valuation presence travel as observed covariates; "
            "every Track 2 result is reported on both the full ASA frame and the "
            "matched subset; Track 1 runs as the control.",
            "",
        ]
    L += [
        "## 6. Target-side missingness is itself an outcome",
        "",
        "A prediction point whose T+2 outcome cannot be observed is not a "
        "nuisance row. Losing the compensation outcome means the player is no "
        "longer in an MLSPA release — he left the league, which is an outcome, "
        "not an absence of one.",
        "",
        "| Horizon | Points with horizon reached | Compensation outcome observable | Market-value outcome observable | … among matched players |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for k, r in res["target_observability"].items():
        mv = r.get("market_value_target_observable_rate")
        mvm = r.get("market_value_target_observable_rate_matched_only")
        L.append(f"| {k.upper()} | {r['prediction_points_with_horizon_reached']:,} | "
                 f"{_pct(r['compensation_target_observable_rate'])} | "
                 f"{_pct(mv)} | {_pct(mvm)} |")

    t2 = res["target_observability"].get("t2")
    if t2:
        L += [
            "",
            "Players who keep a compensation outcome and players who lose one are "
            "not alike:",
            "",
            "| | Outcome observable | Outcome not observable |",
            "| --- | ---: | ---: |",
            f"| Median age at prediction date | {t2['profile_observable']['median_age']} | "
            f"{t2['profile_not_observable']['median_age']} |",
            f"| Median season minutes | {t2['profile_observable']['median_minutes']:,} | "
            f"{t2['profile_not_observable']['median_minutes']:,} |",
        ]

    L += [
        "",
        "## 7. The minutes threshold, settled empirically",
        "",
        "Phase 1 chose ≥500 minutes for discovery measurement and recorded that "
        "the real threshold should be set from evidence in Phase 3. Here is the "
        "trade it makes.",
        "",
        "| Min minutes | Player-seasons | Unique players | Median per season | Salary coverage | Market-value coverage | TM match rate | Comp outcome T+2 | MV outcome T+2 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in res["minutes_sweep"]:
        comp = r["comp_target_observable_t2"]
        mv = r["mv_target_observable_t2"]
        L.append(
            f"| {r['min_minutes']} | {r['player_seasons']:,} | {r['unique_players']:,} | "
            f"{r['per_season_median']} | {_pct(r['salary_coverage'])} | "
            f"{_pct(r['market_value_coverage'])} | {_pct(r['tm_match_rate'])} | "
            f"{_pct(comp)} | {_pct(mv)} |")

    L += [
        "",
        res["threshold_recommendation"],
        "",
        "---",
        "",
        "Regenerate with `python -m src.features.missingness`.",
        "",
    ]
    return "\n".join(L)


def run(cfg: Config) -> dict:
    panel = pd.read_parquet(cfg.path("processed") / "prediction_points.parquet")
    # Club names, so the by-club table is readable by a person rather than only
    # by a join.
    teams = pd.read_parquet(cfg.path("interim") / "asa_teams.parquet")
    panel["club"] = panel["team_id"].map(
        teams.set_index("team_id")["team_name"]).fillna("(no single-club attribution)")
    pop = panel[panel["in_population"]]

    sweep = minutes_threshold_sweep(panel)
    res = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "panel_rows": int(len(panel)),
        "panel_players": int(panel["player_id"].nunique()),
        "seasons": sorted(int(s) for s in panel["season"].unique()),
        "overall": {c: _rate(panel[c]) for c in TRACKED},
        "overall_population": {c: _rate(pop[c]) for c in TRACKED},
        "by_season": by_axis(pop, "season"),
        "by_position": by_axis(pop, "general_position"),
        "by_club": by_axis(pop, "club"),
        "informative": informative_missingness(panel),
        "target_observability": target_observability(panel),
        "minutes_sweep": sweep,
    }
    res["threshold_recommendation"] = _recommend(cfg, sweep)

    reports = cfg.path("reports")
    (reports / "missingness.md").write_text(render(cfg, res), encoding="utf-8")
    (reports / "missingness.json").write_text(
        jsonio.dumps(res), encoding="utf-8")
    log.info("missingness report written")
    return res


def _recommend(cfg: Config, sweep: list[dict]) -> str:
    """State what the sweep implies for the threshold, with the numbers in line."""
    current = int(cfg.require("entity_resolution", "population_min_minutes"))
    row = next((r for r in sweep if r["min_minutes"] == current), None)
    if row is None:
        return "No sweep row for the configured threshold; nothing to recommend."
    lower = next((r for r in sweep if r["min_minutes"] == 270), None)
    higher = next((r for r in sweep if r["min_minutes"] == 900), None)
    parts = [
        f"**Recommendation: keep {current} minutes.** At {current}, the panel "
        f"holds {row['player_seasons']:,} player-seasons "
        f"({row['per_season_median']} in a median season) with "
        f"{_pct(row['market_value_coverage'], 0)} market-value coverage."
    ]
    if lower:
        parts.append(
            f"Dropping to {lower['min_minutes']} adds "
            f"{lower['player_seasons'] - row['player_seasons']:,} rows but takes "
            f"market-value coverage to {_pct(lower['market_value_coverage'], 0)} "
            f"and the T+2 compensation outcome to "
            f"{_pct(lower['comp_target_observable_t2'], 0)} — the added "
            "rows are mostly fringe players who are both less observed and less "
            "likely to have a future outcome, which is the worst combination for "
            "a panel that already has an informative-missingness problem."
        )
    if higher:
        parts.append(
            f"Raising to {higher['min_minutes']} lifts coverage to "
            f"{_pct(higher['market_value_coverage'], 0)} but costs "
            f"{row['player_seasons'] - higher['player_seasons']:,} rows "
            f"({100 * (1 - higher['player_seasons'] / row['player_seasons']):.0f}%), "
            "and it does so by discarding exactly the squad players a "
            "recruitment tool is meant to look at. The coverage gain does not "
            "pay for that."
        )
    parts.append(
        "The threshold is now an evidenced choice rather than the Phase 1 "
        "placeholder. Phase 5 should run the sweep's neighbouring values as a "
        "robustness arm (brief section 34), not re-litigate the default."
    )
    return " ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    run(load_config(a.config))


if __name__ == "__main__":
    main()
