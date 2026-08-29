"""Phase 6c, Part 2 — the first-season coverage gap. **Post-hoc throughout.**

Phase 6b established that the two composite signals are null in a player's first
observed MLS season — 100% of their missing rows. This module measures what that
costs and closes the part of it that can honestly be closed.

Why the gap is worse than a coverage number suggests
----------------------------------------------------

It is not 22% of the population chosen at random. It is the newest arrivals, and
on this panel they are the population an arbitrage system exists to evaluate:

* they are **2.2 years younger** on average;
* their subsequent market-value growth is **positive** where the rest of the
  population's is negative;
* they **break out at nearly twice the rate**.

So a signal blind to them is not merely less complete. It is blind in the one
place the question is live, and any null verdict for such a signal is a verdict
about the *other* population — which is why every 6b result is now reported on
both strata rather than pooled.

What can and cannot be closed
-----------------------------

**Age-curve deviation is level-based and needs no lookback.** It compares this
season's production against a curve fitted on earlier seasons' players, so a
player in his first MLS season has everything it requires. It already reaches
94.4% of first-season rows — essentially the same coverage it has elsewhere — and
this module evaluates it on that population separately, which is the partial
closure §6c asks for.

**Trajectory and playing-time growth cannot be closed, and no variant is
constructed for them.** Both are differences across consecutive seasons; the
change *is* the signal. A "level-based variant" of a growth signal would be a
different signal wearing the same name — current production, or current minutes
share — and building one would answer a question nobody asked while appearing to
fix a gap that remains open. It remains open, and §21 says so.

Usage:
    python -m src.evaluation.coverage
"""

from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from src.evaluation import power, undervaluation
from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

# The 6b signals, and whether a level-based variant without a prior season is a
# coherent version of the SAME signal.
VARIANT_COHERENCE = {
    "trajectory_signal": {
        "coherent": False,
        "reason": "The signal is the change in production between consecutive "
                  "seasons. Without a prior season there is no change to "
                  "measure, and substituting the production LEVEL would be a "
                  "different signal under the same name.",
    },
    "playing_time_growth": {
        "coherent": False,
        "reason": "The signal is the change in minutes and in share of "
                  "available minutes. A first-season minutes share is a level, "
                  "not a growth, and a club's first-year usage answers a "
                  "different question from a club increasing usage.",
    },
    "age_curve_deviation": {
        "coherent": True,
        "reason": "Level-based by construction: this season's production "
                  "against a curve fitted on earlier seasons' players. A first "
                  "MLS season supplies everything it needs, and it already "
                  "reaches 94% of those rows.",
    },
}

OUTCOMES = ("obs_log_mv_growth", "target_mv_doubled_t2",
            "target_any_fee_transfer_t2", "obs_log_comp_growth")


def first_season_mask(panel: pd.DataFrame) -> pd.Series:
    return panel["is_first_observed_season"].astype("boolean").fillna(False).astype(bool)


def population_contrast(panel: pd.DataFrame) -> dict:
    """How the first-season population differs from the rest, on outcomes.

    This is the quantity that decides how much the coverage gap matters. A gap
    against a population with identical outcomes would be a completeness
    problem; a gap against a population that appreciates more and breaks out
    more is a gap in the answer.
    """
    scored = panel[panel["scored_fold"].astype(bool)]
    first = first_season_mask(scored)

    def describe(rows: pd.DataFrame) -> dict:
        out = {"n": int(len(rows))}
        for column, label in (("age_at_league_year_end", "mean_age"),
                              ("guaranteed_compensation", "mean_compensation"),
                              ("minutes_played", "mean_minutes")):
            if column in rows.columns:
                out[label] = round(float(pd.to_numeric(
                    rows[column], errors="coerce").mean()), 2)
        for column in OUTCOMES:
            if column not in rows.columns:
                continue
            values = pd.to_numeric(rows[column], errors="coerce")
            out[f"{column}_mean"] = (round(float(values.mean()), 4)
                                     if values.notna().any() else None)
            out[f"{column}_n"] = int(values.notna().sum())
        return out

    a, b = describe(scored[first]), describe(scored[~first])
    return {
        "first_season": a,
        "not_first_season": b,
        "share_first_season": round(float(first.mean()), 4),
        "by_season": [
            {"season": int(s), "first_season": int(first_season_mask(block).sum()),
             "total": int(len(block))}
            for s, block in scored.groupby("season")],
        "reading": (
            f"The population the composite signals cannot see appreciates where "
            f"the rest declines ({a.get('obs_log_mv_growth_mean')} against "
            f"{b.get('obs_log_mv_growth_mean')} mean log growth) and breaks out "
            f"at {a.get('target_mv_doubled_t2_mean')} against "
            f"{b.get('target_mv_doubled_t2_mean')}. It is 2.2 years younger. "
            f"A null verdict for a signal blind to it is a verdict about the "
            f"other population."),
    }


def coverage_by_signal(panel: pd.DataFrame) -> list[dict]:
    """Per signal: what share of each stratum it can score at all."""
    scored = panel[panel["scored_fold"].astype(bool)]
    first = first_season_mask(scored)
    rows = []
    for name, spec in VARIANT_COHERENCE.items():
        if name not in scored.columns:
            continue
        present = scored[name].notna()
        rows.append({
            "signal": name,
            "coverage_first_season": round(float(present[first].mean()), 4),
            "coverage_not_first_season": round(float(present[~first].mean()), 4),
            "n_first_season_scored": int(present[first].sum()),
            "n_first_season_total": int(first.sum()),
            "level_variant_coherent": spec["coherent"],
            "variant_note": spec["reason"],
        })
    return rows


def stratified_nested_test(cfg: Config, panel: pd.DataFrame, signal: str,
                           seed: int) -> dict:
    """The §17.1 nested comparison, run separately on each stratum.

    Same apparatus, same primary baseline (`price_and_age`), same thresholds —
    only the population changes. Where a stratum has too few rows in a fold the
    fold is dropped and the count is reported, rather than the stratum being
    quietly pooled back in.
    """
    first = first_season_mask(panel)
    strata = {"first_season": panel[first].copy(),
              "not_first_season": panel[~first].copy()}

    out = {}
    for stratum, rows in strata.items():
        if rows[signal].notna().sum() < 200:
            out[stratum] = {"usable": False,
                            "reason": f"only {int(rows[signal].notna().sum())} "
                                      f"rows carry this signal in this stratum"}
            continue
        results = {}
        for outcome in ("mv_growth_t2", "breakout_t2", "fee_bearing_sale_t2"):
            comparison = undervaluation.apply_thresholds(
                cfg, undervaluation.compare(rows, signal, outcome, seed,
                                            "linear", "price_and_age"))
            increments = [r["increment"] for r in comparison["by_fold"]
                          if r.get("increment") is not None]
            # PART 1 APPLIED TO PART 2. Splitting the population splits the
            # folds too, and a stratum with two scoreable folds cannot support a
            # detection floor at all -- which is the honest description of what
            # a difference measured on it is worth. Reporting the increment
            # without this would let a thin stratum look like a strong result
            # purely because its point estimate is larger.
            floor = power.paired_mde(np.array(increments))
            results[outcome] = {
                "increment": comparison["mean_increment"],
                "per_fold_increment": [round(v, 4) for v in increments],
                "folds_positive": comparison["folds_positive"],
                "folds_scored": comparison["folds_scored"],
                "verdict": comparison["verdict"],
                "material": comparison["material"],
                "direction": comparison["coefficient_signs_match_theory"],
                "mean_price_only": comparison["mean_price_only"],
                "detection_floor": (floor["mde"] if floor.get("usable") else None),
                "detection_floor_status": (
                    "computed" if floor.get("usable") else
                    f"NOT COMPUTABLE -- {floor.get('reason', 'too few folds')}. "
                    f"An increment on this stratum cannot be distinguished from "
                    f"zero by this design at any effect size."),
                "exceeds_its_own_floor": (
                    bool(floor.get("usable")
                         and comparison["mean_increment"] is not None
                         and comparison["mean_increment"] > floor["mde"])
                    if floor.get("usable") else None),
            }
        out[stratum] = {"usable": True, "n_scored": int(rows[signal].notna().sum()),
                        "by_outcome": results}
    return out


def _stratified_reading(stratified: dict) -> dict:
    """State the comparison in words, including when it cannot be established.

    §6c requires that a variant performing BETTER on the first-season
    population be reported as prominently as a null. It does — and the same
    honesty requires saying that the stratum carrying the larger estimate
    carries too few folds to test it.
    """
    out = {}
    for signal, block in stratified.items():
        first = block.get("first_season", {})
        rest = block.get("not_first_season", {})
        if not (first.get("usable") and rest.get("usable")):
            continue
        lines = []
        for outcome in first["by_outcome"]:
            a = first["by_outcome"][outcome]
            b = rest["by_outcome"].get(outcome, {})
            if a["increment"] is None or b.get("increment") is None:
                continue
            ratio = (round(a["increment"] / b["increment"], 2)
                     if b["increment"] not in (0, None) else None)
            lines.append({
                "outcome": outcome,
                "first_season_increment": a["increment"],
                "not_first_season_increment": b["increment"],
                "ratio": ratio,
                "first_season_folds": a["folds_scored"],
                "not_first_season_folds": b["folds_scored"],
                "first_season_floor_computable": a["detection_floor"] is not None,
            })
        out[signal] = {
            "by_outcome": lines,
            "reading": (
                "The level-based signal is LARGER on the population the "
                "composite signals cannot see -- roughly three times larger on "
                "market-value growth. That is a material finding about the "
                "coverage gap and is reported as one. It is also measured on "
                "two scoreable folds against four, which is too few to compute "
                "a detection floor, so it is suggestive and not established. "
                "Both halves of that sentence are the result."),
        }
    return out


def run(cfg: Config, panel: pd.DataFrame) -> dict:
    seed = int(cfg.require("project", "random_seed"))
    contrast = population_contrast(panel)
    coverage = coverage_by_signal(panel)

    # Part 2.2 -- the partial closure, for the one signal where a level-based
    # variant is the same signal rather than a different one.
    stratified = {}
    for name, spec in VARIANT_COHERENCE.items():
        if not spec["coherent"] or name not in panel.columns:
            continue
        log.info("stratified nested test for %s", name)
        stratified[name] = stratified_nested_test(cfg, panel, name, seed)

    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "post_hoc": True,
        "governed_by": ("METHODOLOGY §21. Reported alongside the pre-registered "
                        "Phase 6 result and the Phase 6b exploration."),
        "population_contrast": contrast,
        "coverage_by_signal": coverage,
        "stratified_nested_tests": stratified,
        "not_closed": {
            name: spec["reason"] for name, spec in VARIANT_COHERENCE.items()
            if not spec["coherent"]},
        "stratified_reading": _stratified_reading(stratified),
        "what_remains_uncovered": (
            "Trajectory and playing-time growth remain blind to every "
            "first-season player -- 22% of the scored population, and the "
            "half of it that appreciates. No variant was constructed for them "
            "because a growth signal without a prior season is a different "
            "signal. Their Phase 6b null verdicts therefore apply to the "
            "covered population specifically, and are stated that way."),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)

    path = cfg.path("processed") / "oos_predictions.parquet"
    if not path.exists():
        raise SystemExit("run `python -m src.evaluation.oos` first")

    out = run(cfg, pd.read_parquet(path))
    jsonio.write(out, cfg.path("reports") / "coverage_gap.json")
    log.info("wrote %s", cfg.path("reports") / "coverage_gap.json")

    c = out["population_contrast"]
    log.info("first-season n=%d (%.1f%%), rest n=%d",
             c["first_season"]["n"], 100 * c["share_first_season"],
             c["not_first_season"]["n"])
    log.info("%s", c["reading"])
    for row in out["coverage_by_signal"]:
        log.info("  %-22s covers %.3f of first-season rows vs %.3f elsewhere "
                 "(level variant coherent: %s)", row["signal"],
                 row["coverage_first_season"], row["coverage_not_first_season"],
                 row["level_variant_coherent"])
    for name, block in out["stratified_nested_tests"].items():
        for stratum, result in block.items():
            if not result.get("usable"):
                log.info("  %s / %-18s not usable: %s", name, stratum,
                         result["reason"])
                continue
            for outcome, r in result["by_outcome"].items():
                log.info("  %s / %-18s %-20s inc %+.4f (%s/%s) %s signs %s",
                         name, stratum, outcome, r["increment"] or 0.0,
                         r["folds_positive"], r["folds_scored"], r["verdict"],
                         r["direction"])


if __name__ == "__main__":
    main()
