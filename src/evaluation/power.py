"""Phase 6c, Part 1 — the detection floor. **Post-hoc throughout.**

This project's central claim is a negative: no signal demonstrated selection
value beyond a cheap-players heuristic. The obvious objection is that the
evaluation lacked the power to see a real but modest edge, and the objection is
worth answering with a number rather than conceding.

So: **given this design, how large would a true edge have had to be before this
evaluation would reliably have seen it?**

The two arms, and why they get different treatments
---------------------------------------------------

**The ordering arm** — a model-ranked portfolio against the cheapest-players
baseline — is a *paired* comparison across five seasons. Both portfolios are
drawn from the same population in the same year and face the same market, so the
pairing removes the year effect and is the right test. It also means n = 5, and
five is a small number in a way this module is arranged to make impossible to
overlook.

**The fit-increment arm** — the nested tests of §17.1 — is also paired across the
same five folds: each fold produces one increment, and the question is whether
their mean is distinguishable from zero.

A player-level figure is computed for the ordering arm as well, and is reported
as the **optimistic bound** rather than as the answer. Players repeat across
seasons and portfolios overlap between strategies, so its independence
assumption is false in a direction that makes it too small.

What is assumed, stated rather than buried
------------------------------------------

* two-sided α = 0.05 and power = 0.80, the conventional pair;
* a paired *t* test on the observed season-level differences;
* the standard deviation estimated from those same observations — **which is
  itself estimated on 4 degrees of freedom**, so the floor is reported with an
  interval rather than as a point.

None of these is a modelling choice that could have gone the other way and been
hidden. They are the assumptions, and the result means nothing without them.

Usage:
    python -m src.evaluation.power
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd
from scipy import stats

from src.evaluation import backtest
from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

ALPHA = 0.05
POWER = 0.80

# The comparisons the detection floor is computed for. The first is the one the
# project's negative claim rests on.
PAIRS = (
    ("model_predicted_mv_growth", "cheapest"),
    ("opportunity_score", "cheapest"),
    ("model_predicted_mv_growth", "random"),
    ("signal_6b_age_curve", "cheapest"),
)


def paired_mde(differences: np.ndarray, alpha: float = ALPHA,
               power: float = POWER) -> dict:
    """Smallest true mean difference a paired *t* test would reliably detect.

    ``(t_{1-α/2, df} + t_{power, df}) × sd / √n`` — the textbook approximation,
    which is accurate enough here and has the virtue that every term is visible.

    The interval comes from the sampling distribution of the variance: with
    df = n − 1 the sd itself is uncertain, and at n = 5 it is *very* uncertain.
    Reporting the floor as a point estimate would hide that the floor has a
    confidence interval nearly as wide as the quantity it bounds.
    """
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 3:
        return {"usable": False, "n": n, "reason": "fewer than three pairs"}

    df = n - 1
    sd = float(np.std(d, ddof=1))
    multiplier = float(stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(power, df))
    mde = multiplier * sd / np.sqrt(n)

    # 95% interval on sd, hence on the floor.
    lo_var = df * sd**2 / stats.chi2.ppf(0.975, df)
    hi_var = df * sd**2 / stats.chi2.ppf(0.025, df)

    observed = float(np.mean(d))
    t_stat = observed / (sd / np.sqrt(n)) if sd > 0 else np.nan
    return {
        "usable": True,
        "n_pairs": n,
        "observed_mean_difference": round(observed, 4),
        "sd_of_differences": round(sd, 4),
        "standard_error": round(sd / np.sqrt(n), 4),
        "alpha": alpha,
        "power": power,
        "t_multiplier": round(multiplier, 4),
        "mde": round(float(mde), 4),
        "mde_ci": [round(float(multiplier * np.sqrt(lo_var) / np.sqrt(n)), 4),
                   round(float(multiplier * np.sqrt(hi_var) / np.sqrt(n)), 4)],
        "observed_t": round(float(t_stat), 4) if np.isfinite(t_stat) else None,
        "observed_p_two_sided": (round(float(2 * (1 - stats.t.cdf(abs(t_stat), df))), 4)
                                 if np.isfinite(t_stat) else None),
        # The ratio a reader should look at: how many times larger than the
        # observed effect the detectable one would have had to be.
        "mde_over_observed": (round(float(mde / abs(observed)), 2)
                              if observed != 0 else None),
    }


def two_sample_mde(sd: float, n_per_group: int, alpha: float = ALPHA,
                   power: float = POWER) -> dict:
    """The optimistic bound: an unpaired comparison of pooled player outcomes.

    Reported because a reader will ask why 100 players per strategy is not 100
    independent observations. It is not, because the same players recur across
    seasons and the two portfolios overlap — so this figure is **too small**, and
    it is labelled that rather than averaged with the honest one.
    """
    if not np.isfinite(sd) or n_per_group < 3:
        return {"usable": False}
    multiplier = float(stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power))
    return {
        "usable": True,
        "sd_within_portfolio": round(float(sd), 4),
        "n_per_group": int(n_per_group),
        "mde": round(float(multiplier * sd * np.sqrt(2 / n_per_group)), 4),
        "caveat": ("Assumes independent players. They are not -- the same "
                   "players recur across seasons and the two portfolios "
                   "overlap -- so this is an OPTIMISTIC bound, not the answer."),
    }


def in_reader_units(log_difference: float, median_value_eur: float,
                    portfolio_size: int) -> dict:
    """A log-growth difference, translated into something a reader can weigh.

    A difference of ``d`` in log growth is a multiplicative difference of
    ``e^d − 1`` in end-of-window value. The portfolio figure multiplies that by
    the median market value of the selected players and by the shortlist size —
    an **illustration with the arithmetic shown**, not a valuation: it assumes
    every player sits at the median and it nets off no acquisition cost, which
    this project does not observe.
    """
    factor = float(np.exp(log_difference))
    return {
        "log_growth_difference": round(float(log_difference), 4),
        "end_value_multiple": round(factor, 3),
        "end_value_pct_difference": round(100 * (factor - 1), 1),
        "median_selected_market_value_eur": round(float(median_value_eur), 0),
        "portfolio_size": int(portfolio_size),
        "illustrative_portfolio_difference_eur": round(
            float(portfolio_size * median_value_eur * (factor - 1)), 0),
        "caveat": ("An illustration, not a valuation: every player is held at "
                   "the median value and no acquisition cost is netted off, "
                   "because none is observed. Brief §29 forbids the return "
                   "framing and this figure is not one."),
    }


# --------------------------------------------------------------------------

def ordering_arm(cfg: Config, bt: dict, panel: pd.DataFrame) -> dict:
    """Detection floor for the portfolio comparisons."""
    block = bt["strategies"]["top_n_only"]
    top_n = int(bt["top_n"])
    scored = backtest.add_derived_columns(panel[panel["scored_fold"].astype(bool)])
    backtest.register_score_strategies(scored)
    seed = int(cfg.require("project", "random_seed"))

    def per_season(name: str) -> dict[int, float]:
        return {int(r["season"]): r["median_log_mv_growth"]
                for r in block[name]["by_season"]
                if r.get("median_log_mv_growth") is not None}

    def portfolio_rows(name: str) -> pd.DataFrame:
        picked = [backtest.select(b, name, top_n, seed, None)
                  for _, b in scored.groupby("season")]
        return pd.concat(picked) if picked else scored.iloc[:0]

    results = []
    for treatment, control in PAIRS:
        if treatment not in block or control not in block:
            continue
        a, b = per_season(treatment), per_season(control)
        seasons = sorted(set(a) & set(b))
        differences = np.array([a[s] - b[s] for s in seasons])
        floor = paired_mde(differences)

        rows = portfolio_rows(treatment)
        growth = pd.to_numeric(rows["obs_log_mv_growth"], errors="coerce").dropna()
        values = pd.to_numeric(rows["market_value_eur"], errors="coerce").dropna()

        entry = {
            "treatment": treatment, "control": control,
            "seasons": seasons,
            "per_season_difference": {int(s): round(a[s] - b[s], 4) for s in seasons},
            "paired": floor,
            "player_level_optimistic": two_sample_mde(
                float(growth.std(ddof=1)) if len(growth) > 2 else np.nan,
                int(len(growth))),
        }
        if floor.get("usable") and len(values):
            entry["mde_in_reader_units"] = in_reader_units(
                floor["mde"], float(values.median()), top_n)
            entry["observed_in_reader_units"] = in_reader_units(
                floor["observed_mean_difference"], float(values.median()), top_n)
        results.append(entry)
    return {"comparisons": results}


def increment_arm(signal: dict) -> dict:
    """Detection floor for the nested-increment tests of §17.1.

    Each fold contributes one increment; the question is whether their mean is
    distinguishable from zero, so it is the same paired calculation on a
    different quantity.
    """
    results = []
    for comparison in signal["comparisons"]:
        if comparison["family"] != "linear" or comparison["baseline"] != "price_and_age":
            continue
        increments = [r["increment"] for r in comparison["by_fold"]
                      if r.get("increment") is not None]
        floor = paired_mde(np.array(increments))
        if not floor.get("usable"):
            continue
        results.append({
            "signal": comparison["signal"],
            "outcome": comparison["outcome"],
            "phase": comparison.get("phase", "6"),
            "metric": comparison["metric"],
            "observed_increment": comparison["mean_increment"],
            "verdict": comparison["verdict"],
            "mde": floor["mde"],
            "mde_ci": floor["mde_ci"],
            "mde_over_observed": floor["mde_over_observed"],
            "n_pairs": floor["n_pairs"],
            # The materiality line §17.1 fixed in advance, for comparison with
            # the floor. A floor above it means the pre-registered threshold was
            # below what the design could resolve.
            "detectable_at_materiality_threshold": bool(floor["mde"] <= 0.01),
        })
    return {"comparisons": sorted(results, key=lambda r: -abs(r["observed_increment"] or 0))}


def headline(ordering: dict) -> dict:
    """The one sentence §6c asks to sit beside the negative finding."""
    primary = next((c for c in ordering["comparisons"]
                    if c["treatment"] == "model_predicted_mv_growth"
                    and c["control"] == "cheapest"), None)
    if not primary or not primary["paired"].get("usable"):
        return {"usable": False}

    floor = primary["paired"]["mde"]
    units = primary.get("mde_in_reader_units", {})
    observed = primary["paired"]["observed_mean_difference"]
    return {
        "usable": True,
        "sentence": (
            f"Given this design — five seasons, twenty-player portfolios, and "
            f"the observed season-to-season variance — an edge smaller than "
            f"{floor:.2f} log points of market-value growth "
            f"({units.get('end_value_pct_difference', float('nan')):.0f}% in "
            f"end-of-window value) would not have been distinguishable from "
            f"zero at 80% power. The observed edge over picking the cheapest "
            f"players is {observed:+.2f}."),
        "mde_log_points": floor,
        "mde_pct_end_value": units.get("end_value_pct_difference"),
        "observed_difference": observed,
        "ratio": primary["paired"].get("mde_over_observed"),
        "verdict": (
            "THE FLOOR IS HIGH. This design can rule out a large edge and "
            "cannot rule out a useful one. The negative finding should be read "
            "as 'no large effect was detectable', not as 'no effect exists' -- "
            "and that is a limitation of the evaluation, not a property of the "
            "signal."
            if floor > 0.20 else
            "The floor is small relative to a plausible real edge, so the "
            "negative finding constrains the effect meaningfully."),
    }


def run(cfg: Config, bt: dict, signal: dict, panel: pd.DataFrame) -> dict:
    ordering = ordering_arm(cfg, bt, panel)
    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "post_hoc": True,
        "governed_by": ("METHODOLOGY §21. Reported alongside the pre-registered "
                        "Phase 6 result and the Phase 6b exploration, never in "
                        "place of either."),
        "assumptions": {
            "alpha": ALPHA,
            "power": POWER,
            "test": "paired two-sided t on season-level differences",
            "sd_estimated_from": "the same observed differences, on n-1 degrees "
                                 "of freedom -- which is why the floor is "
                                 "reported with an interval",
            "note": ("The player-level figure assumes independent players and "
                     "they are not, so it is an optimistic bound and is "
                     "labelled one rather than averaged in."),
        },
        "ordering_arm": ordering,
        "increment_arm": increment_arm(signal),
        "headline": headline(ordering),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    reports = cfg.path("reports")

    panel_path = cfg.path("processed") / "opportunity_scores.parquet"
    if not panel_path.exists():
        raise SystemExit("run `python -m src.evaluation.opportunity` first")

    out = run(cfg,
              json.loads((reports / "backtest.json").read_text(encoding="utf-8")),
              json.loads((reports / "undervaluation_signal.json").read_text(encoding="utf-8")),
              pd.read_parquet(panel_path))
    jsonio.write(out, reports / "detection_floor.json")
    log.info("wrote %s", reports / "detection_floor.json")

    for c in out["ordering_arm"]["comparisons"]:
        p = c["paired"]
        if not p.get("usable"):
            continue
        log.info("%-30s vs %-12s observed %+.4f  floor %.4f [%.3f, %.3f]  "
                 "floor/observed %sx  p=%s",
                 c["treatment"], c["control"], p["observed_mean_difference"],
                 p["mde"], p["mde_ci"][0], p["mde_ci"][1],
                 p["mde_over_observed"], p["observed_p_two_sided"])
    h = out["headline"]
    if h.get("usable"):
        log.info("HEADLINE: %s", h["sentence"])
        log.info("VERDICT: %s", h["verdict"])


if __name__ == "__main__":
    main()
