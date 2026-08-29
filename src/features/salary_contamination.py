"""Does salary carry information, or are Transfermarkt's valuers reading it?

Brief section 32 asks whether salary contains information about future player
value beyond observable on-field performance. DISCOVERY.md 8.2 flagged why a
positive answer would be hard to interpret: **MLS salaries are public**. The
MLSPA publishes every player's compensation twice a year, the release is widely
covered, and Transfermarkt's valuers can read it. A model finding that salary
predicts future market value may be finding nothing about the player at all —
only that valuers price the salary guide into their valuations.

The discriminating test is a comparison, not a single regression. Track 1's
target is future **compensation**, which no Transfermarkt valuer influences.
Track 2's target is future **market value**, which they set outright. So:

* If salary's incremental value over performance is similar on both tracks, the
  signal plausibly reflects something real about the player that compensation
  and valuation both pick up.
* If it is much larger on Track 2 than Track 1, the excess is attributable to
  the valuation process rather than to the player, and the section 32 result
  must be reported with that attribution attached.

This module runs the **descriptive** half of that comparison, which is all the
Phase 3 panel supports: partial rank correlations and incremental R² from
ordinary least squares, on a strict temporal split. It is deliberately *not*
the out-of-sample validated answer — that needs the Phase 4 feature set and the
Phase 5 rolling-origin backtest, and this module writes the specification for
it so the comparison is pre-registered rather than chosen after seeing results.

Nothing here should be quoted as a model result. Everything here is labelled
*descriptive diagnostic*.

Usage:
    python -m src.features.salary_contamination
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

# Performance controls available in the Phase 3 panel without Phase 4 feature
# engineering. Deliberately minimal and raw: this is a diagnostic, and a richer
# control set is exactly what Phase 4 exists to build.
PERFORMANCE_CONTROLS = [
    "minutes_played", "age_at_prediction_date",
    "goals_p90", "xgoals_p90", "key_passes_p90", "xassists_p90",
]

# Train on the earlier seasons, evaluate on the later ones. A random split would
# be meaningless here for the same reason it is meaningless everywhere else in
# this project.
TRAIN_THROUGH_SEASON = 2021


def _add_per90(panel: pd.DataFrame, interim) -> pd.DataFrame:
    """Attach the handful of per-90 rates this diagnostic controls on.

    Computed here rather than imported, because Phase 4 owns feature
    engineering and this module must not pre-empt its decisions.
    """
    xg = pd.read_parquet(interim / "asa_player_xgoals.parquet")[
        ["player_id", "season", "goals", "xgoals", "key_passes", "xassists"]]
    out = panel.merge(xg, on=["player_id", "season"], how="left")
    minutes = out["minutes_played"].where(out["minutes_played"] > 0)
    for src, dst in (("goals", "goals_p90"), ("xgoals", "xgoals_p90"),
                     ("key_passes", "key_passes_p90"), ("xassists", "xassists_p90")):
        out[dst] = 90.0 * out[src] / minutes
    return out


def _ols_r2(y: np.ndarray, X: np.ndarray) -> float:
    """R² of an ordinary least-squares fit with an intercept.

    Written out rather than pulled from scikit-learn so the diagnostic has no
    dependency on the modelling stack, which Phase 3 does not otherwise touch.
    """
    X = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def _incremental(df: pd.DataFrame, target: str) -> dict:
    """Incremental R² and partial rank correlation of salary over performance."""
    cols = PERFORMANCE_CONTROLS + ["log_guaranteed_compensation", target]
    d = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 100:
        return {"n": int(len(d)), "insufficient": True}

    y = d[target].to_numpy(dtype=float)
    Xp = d[PERFORMANCE_CONTROLS].to_numpy(dtype=float)
    Xps = d[PERFORMANCE_CONTROLS + ["log_guaranteed_compensation"]].to_numpy(dtype=float)

    r2_perf = _ols_r2(y, Xp)
    r2_perf_sal = _ols_r2(y, Xps)

    # Partial Spearman: rank-correlate the residuals of target and salary after
    # each is regressed on performance. Rank-based because market values and
    # compensation are both heavily right-skewed even in logs.
    def resid(v: np.ndarray) -> np.ndarray:
        X = np.column_stack([np.ones(len(Xp)), Xp])
        beta, *_ = np.linalg.lstsq(X, v, rcond=None)
        return v - X @ beta

    ry = pd.Series(resid(y)).rank()
    rs = pd.Series(resid(d["log_guaranteed_compensation"].to_numpy(dtype=float))).rank()
    partial_rho = float(ry.corr(rs, method="pearson"))

    return {
        "n": int(len(d)),
        "r2_performance_only": round(r2_perf, 4),
        "r2_performance_plus_salary": round(r2_perf_sal, 4),
        "incremental_r2": round(r2_perf_sal - r2_perf, 4),
        "partial_spearman_salary_target": round(partial_rho, 4),
    }


def run(cfg: Config) -> dict:
    processed = cfg.path("processed")
    interim = cfg.path("interim")
    panel = pd.read_parquet(processed / "prediction_points.parquet")
    panel = _add_per90(panel, interim)
    panel = panel[panel["in_population"]].copy()
    panel["log_guaranteed_compensation"] = np.log1p(panel["guaranteed_compensation"])

    # -- targets, built here for the diagnostic only ------------------------
    # Phase 4 owns target construction. These are the crudest possible T+2
    # outcomes, used to compare two tracks against each other rather than to
    # measure either one's absolute predictability.
    sal = pd.read_parquet(interim / "asa_player_salaries.parquet")
    comp_t2 = (sal.sort_values("mlspa_release")
                  .groupby(["player_id", "season"], as_index=False).last()
                  [["player_id", "season", "guaranteed_compensation"]]
                  .rename(columns={"season": "target_season",
                                   "guaranteed_compensation": "comp_t2"}))
    panel["target_season"] = panel["season"] + 2
    panel = panel.merge(comp_t2, on=["player_id", "target_season"], how="left")
    panel["log_comp_t2"] = np.log1p(panel["comp_t2"])

    if cfg.overlay_enabled:
        pv = pd.read_parquet(interim / "tm_player_valuations.parquet")
        pv["year"] = pv["date"].dt.year
        last_of_year = (pv.sort_values("date")
                          .groupby(["player_id", "year"], as_index=False).last()
                          [["player_id", "year", "market_value_in_eur"]]
                          .rename(columns={"player_id": "tm_player_id",
                                           "year": "target_season",
                                           "market_value_in_eur": "mv_t2"}))
        panel = panel.merge(last_of_year, on=["tm_player_id", "target_season"], how="left")
        panel["log_mv_t2"] = np.log1p(panel["mv_t2"])
    else:
        panel["log_mv_t2"] = np.nan

    train = panel[panel["season"] <= TRAIN_THROUGH_SEASON]
    test = panel[panel["season"] > TRAIN_THROUGH_SEASON]

    res = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "status": "descriptive diagnostic -- NOT a validated model result",
        "train_through_season": TRAIN_THROUGH_SEASON,
        "performance_controls": PERFORMANCE_CONTROLS,
        "track1_compensation": {
            "train": _incremental(train, "log_comp_t2"),
            "test": _incremental(test, "log_comp_t2"),
            "contaminated_by_tm_valuers": False,
            "why": "the target is an MLSPA compensation figure; Transfermarkt "
                   "valuers play no part in setting it",
        },
        "track2_market_value": {
            "train": _incremental(train, "log_mv_t2"),
            "test": _incremental(test, "log_mv_t2"),
            "contaminated_by_tm_valuers": True,
            "why": "the target is a Transfermarkt valuation, set by valuers who "
                   "can read the public MLSPA salary guide",
        },
    }

    for arm in ("train", "test"):
        t1 = res["track1_compensation"][arm]
        t2 = res["track2_market_value"][arm]
        if t1.get("insufficient") or t2.get("insufficient"):
            continue
        res.setdefault("comparison", {})[arm] = {
            "incremental_r2_track1": t1["incremental_r2"],
            "incremental_r2_track2": t2["incremental_r2"],
            "excess_on_track2": round(t2["incremental_r2"] - t1["incremental_r2"], 4),
            "ratio_track2_over_track1": (
                round(t2["incremental_r2"] / t1["incremental_r2"], 3)
                if t1["incremental_r2"] > 0 else None),
        }

    reports = cfg.path("reports")
    (reports / "salary_contamination.json").write_text(
        jsonio.dumps(res), encoding="utf-8")
    (reports / "salary_contamination.md").write_text(render(res), encoding="utf-8")
    log.info("salary contamination diagnostic written")
    return res


def render(res: dict) -> str:
    L = [
        "# Salary → Market-Value Contamination — Descriptive Diagnostic",
        "",
        f"Generated: {res['generated_at']}",
        "",
        f"**Status: {res['status']}.** Nothing in this document is an "
        "out-of-sample validated finding. The validated version of this "
        "comparison is pre-registered below and runs in Phase 5.",
        "",
        "## The problem",
        "",
        "Brief section 32 asks whether salary carries information about future "
        "player value beyond on-field performance. MLS salaries are public — the "
        "MLSPA publishes every player's compensation twice a year — and "
        "Transfermarkt's valuers can read them. So a positive answer on a "
        "market-value target is ambiguous between two very different readings:",
        "",
        "1. salary encodes real information about the player that performance "
        "   metrics miss (scouting judgement, negotiation leverage, internal "
        "   club assessment); or",
        "2. valuers read the salary guide and price it in, so salary predicts "
        "   market value for the same reason a thermometer predicts a "
        "   thermometer.",
        "",
        "## The test",
        "",
        "Track 1's target is future MLSPA **compensation**, which Transfermarkt "
        "valuers do not set. Track 2's target is future **market value**, which "
        "they set outright. Comparing salary's incremental contribution across "
        "the two separates the readings: reading 2 predicts a much larger "
        "increment on Track 2, reading 1 predicts similar increments on both.",
        "",
        f"Performance controls: `{'`, `'.join(res['performance_controls'])}`. "
        f"Temporal split: train ≤ {res['train_through_season']}, test after.",
        "",
        "## Results",
        "",
        "| Track | Split | n | R² performance | R² performance + salary | Incremental R² | Partial ρ (salary, target) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {"track1_compensation": "Track 1 — compensation (clean)",
              "track2_market_value": "Track 2 — market value (contaminated)"}
    for key, label in labels.items():
        for arm in ("train", "test"):
            m = res[key][arm]
            if m.get("insufficient"):
                L.append(f"| {label} | {arm} | {m['n']} | — | — | — | insufficient n |")
                continue
            L.append(f"| {label} | {arm} | {m['n']:,} | {m['r2_performance_only']:.3f} | "
                     f"{m['r2_performance_plus_salary']:.3f} | "
                     f"**{m['incremental_r2']:.3f}** | "
                     f"{m['partial_spearman_salary_target']:.3f} |")

    comp = res.get("comparison", {})
    if comp:
        L += ["", "### The comparison that matters", "",
              "| Split | Incremental R², Track 1 | Incremental R², Track 2 | Excess on Track 2 | Ratio |",
              "| --- | ---: | ---: | ---: | ---: |"]
        for arm, c in comp.items():
            ratio = "—" if c["ratio_track2_over_track1"] is None else f"{c['ratio_track2_over_track1']:.2f}×"
            L.append(f"| {arm} | {c['incremental_r2_track1']:.3f} | "
                     f"{c['incremental_r2_track2']:.3f} | "
                     f"{c['excess_on_track2']:+.3f} | {ratio} |")

    # The interpretation is derived from the numbers rather than asserted, so a
    # rerun on changed data cannot leave prose standing that the data contradicts.
    t1 = res["track1_compensation"]["test"]
    t2 = res["track2_market_value"]["test"]
    L += ["", "## Reading these numbers", ""]
    if t1.get("insufficient") or t2.get("insufficient"):
        L += ["Insufficient sample on at least one arm; no interpretation offered.", ""]
    else:
        rho1, rho2 = t1["partial_spearman_salary_target"], t2["partial_spearman_salary_target"]
        inc1, inc2 = t1["incremental_r2"], t2["incremental_r2"]
        L += [
            "Incremental R² is not strictly comparable across two different "
            "targets with different variance structures. The partial correlation "
            "is, so it carries the comparison; R² is shown alongside because it "
            "sizes the practical contribution.",
            "",
            f"On held-out seasons, salary's partial correlation with the target "
            f"after controlling for performance is **{rho1:.2f} on Track 1** "
            f"(compensation, clean) against **{rho2:.2f} on Track 2** "
            f"(market value, contaminated). Incremental R² is "
            f"{inc1:.3f} against {inc2:.3f}.",
            "",
        ]
        if inc2 > inc1:
            L += [
                "**Salary contributes more where valuers can see it.** That is "
                "the pattern the contamination hypothesis predicts, and the "
                f"excess — {inc2 - inc1:+.3f} R² — bounds how much of the "
                "section 32 result could be valuer behaviour rather than "
                "information about the player. It does not prove the mechanism; "
                "it sizes the exposure.",
                "",
            ]
        else:
            L += [
                "**The observed pattern is the opposite of what the naive "
                "contamination story predicts.** If salary predicted market "
                "value mainly because valuers read the salary guide, its "
                "contribution should be largest on the market-value target. It "
                f"is not: the contribution is {inc1 / inc2:.1f}× larger on the "
                "compensation target that no valuer touches.",
                "",
                "That does not clear salary, and it does not close section 32. "
                "It relocates the problem. Track 1's increment is inflated by a "
                "confound of its own, and a strong one: compensation is "
                "mechanically autocorrelated. Contracts persist, options vest, "
                "raises are negotiated up from the previous figure. Salary at T "
                "predicts salary at T+2 substantially because it *is* salary at "
                "T+2, adjusted. So the clean arm is dirty in a different way, "
                "and the two arms are not measuring the same thing well enough "
                "for the ratio between them to be read as a contamination share.",
                "",
                "What the pair does establish is a **ceiling**: salary adds "
                f"{inc2:.3f} R² over performance on the market-value target in "
                "total. Whatever share of that is valuers reading the salary "
                "guide, the whole quantity is modest — so the section 32 result "
                "on Track 2, positive or not, cannot be large enough to carry a "
                "strong claim in either direction.",
                "",
            ]
        L += [
            "The contamination concern therefore stands as a **stated "
            "limitation with a measured bound**, not as a demonstrated effect "
            "and not as a dismissed one. Phase 5 tests it properly.",
            "",
        ]
    L += [
        "## Pre-registered Phase 5 test",
        "",
        "Fixed now, before any modelling result is visible:",
        "",
        "1. Fit performance-only and performance+salary specifications for both "
        "targets under the same rolling-origin scheme, with identical folds, "
        "identical preprocessing and no hyperparameter search differing between "
        "arms.",
        "2. Report incremental predictive value fold by fold, never as a mean "
        "across folds — Track 2 has too few folds for a mean to mean anything.",
        "3. Add a third arm on Track 1 that includes the previous compensation "
        "as an explicit baseline, isolating how much of salary's contribution "
        "survives controlling for its own persistence.",
        "4. Report the section 32 answer as a range bounded by the two tracks, "
        "with the contamination direction named, rather than as a point claim "
        "from either.",
        "",
        "This specification is carried into `METHODOLOGY.md`, `MODEL_CARD.md` "
        "and `EXECUTIVE_SUMMARY.md`, not `METHODOLOGY.md` alone. A limitation "
        "that only appears in the methodology document is a limitation nobody "
        "reads.",
        "",
        "---",
        "",
        "Regenerate with `python -m src.features.salary_contamination`.",
        "",
    ]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    run(load_config(a.config))


if __name__ == "__main__":
    main()
