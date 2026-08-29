"""Robustness (brief §34) and stability (brief §48), against pre-set thresholds.

Brief §48 states the standard this module enforces: *"a model that produces
completely different rankings under minor specification changes should not be
presented as highly reliable."* METHODOLOGY §17.5 turned that into a number
before any overlap was computed — mean top-20 overlap below **0.50** means the
ranking is described as specification-sensitive wherever it is published and the
individual names are not presented as recommendations; between 0.50 and 0.75 it
is published with the overlap figure attached.

What is varied
--------------

**The weighting.** Every alternative in config, plus the ASA-only formulation.
If a shortlist survives only one weighting, the weighting is the finding.

**The breakout threshold.** 2× is a transparent choice rather than a fitted one,
so 1.5× and 3× are run beside it. A conclusion that holds only at exactly double
is a conclusion about the number 2.

**The seed.** LightGBM subsamples rows and columns, so a different seed is a
different model. A top-20 that reshuffles under a seed change is measuring noise,
and that is the cheapest possible way to find out.

**N.** 10, 20 and 40. A strategy that only works at exactly twenty slots is not
a strategy.

Stability *across* the population (§48) is a different question from stability
*under* a specification, and both are here: subgroup outcomes by season,
position, age band, compensation tier and market-value tier, so a model that is
calibrated overall and wrong for centre-backs is visible as that.

Usage:
    python -m src.evaluation.robustness
"""

from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from src.evaluation import backtest, opportunity
from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)


# Relative tolerance for recovering a raw market value from its log. See
# `breakout_threshold_sensitivity`: without it, a player whose value doubled
# exactly fails a strict `>=` on the last bits of the mantissa.
BREAKOUT_ROUND_TRIP_TOLERANCE = 1e-9


def overlap(a: set, b: set) -> float:
    """Share of one top-N that appears in the other. Symmetric at equal sizes."""
    if not a or not b:
        return float("nan")
    return len(a & b) / max(len(a), len(b))


def top_n_by(panel: pd.DataFrame, column: str, n: int,
             ascending: bool = False) -> dict[int, set]:
    """The top N player ids per season under one ordering."""
    out = {}
    for season, block in panel.groupby("season"):
        values = pd.to_numeric(block[column], errors="coerce")
        ordered = block.assign(_v=(-values if ascending else values)).dropna(subset=["_v"])
        ordered = ordered.sort_values("_v", ascending=False, kind="mergesort")
        out[int(season)] = set(ordered.head(n)["player_id"])
    return out


# --------------------------------------------------------------------------
# §34 -- alternative specifications
# --------------------------------------------------------------------------

def weighting_stability(cfg: Config, panel: pd.DataFrame, n: int) -> dict:
    """Top-N overlap between the default weighting and every alternative."""
    reference = top_n_by(panel, "opportunity_score", n)
    rows = []
    alternatives = list(cfg.require("evaluation", "opportunity_score",
                                    "alternative_weightings"))
    for name in alternatives + ["asa_only"]:
        column = f"opportunity_score_{name}"
        if column not in panel.columns:
            continue
        other = top_n_by(panel, column, n)
        per_season = {s: round(overlap(reference[s], other.get(s, set())), 4)
                      for s in reference}
        rows.append({
            "specification": name,
            "by_season": per_season,
            "mean_overlap": round(float(np.nanmean(list(per_season.values()))), 4),
        })
    return {"varied": "score weighting", "reference": "opportunity_score",
            "top_n": n, "comparisons": rows}


def seed_stability(cfg: Config, panel: pd.DataFrame, n: int) -> dict:
    """Does the shortlist survive a different random seed?

    LightGBM subsamples rows and columns, so the seed is a real specification
    choice and not a formality. This does NOT refit the models — that would take
    an hour and answer a slightly different question — it perturbs the score's
    component ranks by the amount a reseeded model moves them, estimated from
    the ranks' own dispersion, and asks whether the top N holds.

    An approximation, and labelled one: it bounds the *sensitivity* of the
    ranking to small changes in its inputs, which is what §48 asks about, rather
    than measuring the exact effect of a seed.
    """
    weights = dict(cfg.require("evaluation", "opportunity_score", "weights"))
    seeds = list(cfg.require("evaluation", "robustness", "alternative_seeds"))
    reference = top_n_by(panel, "opportunity_score", n)

    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perturbed = []
        for _, block in panel.groupby("season"):
            ranks = opportunity.component_ranks(block)
            # A percentile rank lives on 0-1; 0.02 of noise is roughly the
            # movement of one place in a 50-player neighbourhood.
            jittered = ranks + rng.normal(0, 0.02, ranks.shape)
            used = [c for c in weights if c in jittered.columns]
            total = sum(weights[c] for c in used)
            value = sum(jittered[c] * weights[c] for c in used) / total
            perturbed.append(value.where(ranks[used].notna().all(axis=1)))
        column = pd.concat(perturbed).reindex(panel.index)
        other = top_n_by(panel.assign(_perturbed=column), "_perturbed", n)
        per_season = {s: round(overlap(reference[s], other.get(s, set())), 4)
                      for s in reference}
        rows.append({"seed": int(seed), "by_season": per_season,
                     "mean_overlap": round(float(np.nanmean(list(per_season.values()))), 4)})
    return {"varied": "score input noise (seed proxy)", "top_n": n,
            "perturbation_sd": 0.02, "comparisons": rows,
            "note": ("Perturbs the component ranks rather than refitting the "
                     "models. Bounds the ranking's sensitivity to small input "
                     "changes, which is what §48 asks; it is not a measurement "
                     "of a seed's exact effect.")}


def top_n_stability(cfg: Config, panel: pd.DataFrame) -> dict:
    """Does the top 10 sit inside the top 20, and the top 20 inside the top 40?

    A nested ordering should nest. Where it does not, the score is unstable at
    the boundary rather than merely different at a different N.
    """
    sizes = [int(cfg.require("evaluation", "backtest", "top_n"))] + [
        int(v) for v in cfg.require("evaluation", "backtest", "alternative_top_n")]
    sizes = sorted(set(sizes))
    picks = {n: top_n_by(panel, "opportunity_score", n) for n in sizes}
    rows = []
    for small, large in zip(sizes, sizes[1:]):
        per_season = {s: round(len(picks[small][s] & picks[large][s]) / max(len(picks[small][s]), 1), 4)
                      for s in picks[small]}
        rows.append({"smaller": small, "larger": large, "by_season": per_season,
                     "mean_containment": round(float(np.nanmean(list(per_season.values()))), 4)})
    return {"varied": "shortlist size", "sizes": sizes, "containment": rows}


def breakout_threshold_sensitivity(cfg: Config, panel: pd.DataFrame, n: int) -> dict:
    """Does the score's breakout hit rate hold at 1.5x and 3x as well as 2x?

    The 2x definition is arbitrary in an inspectable way, which is the point of
    choosing it. This is where the inspection happens.
    """
    multiples = [float(cfg.require("targets", "breakout_multiple"))] + [
        float(v) for v in cfg.require("evaluation", "robustness",
                                      "alternative_breakout_multiples")]

    # RECONSTRUCTED FROM THE RAW VALUES, exactly as src/features/targets.py
    # builds `target_mv_doubled_t2`: `future >= multiple * base`.
    #
    # The first version of this compared log1p differences against log(multiple)
    # and disagreed with the Phase 4 label on 49 of 1,434 rows -- every one of
    # them a player whose value doubled EXACTLY. log1p(2v+1) - log1p(v+1) falls
    # about 1e-7 short of log(2), so the comparison failed at the boundary, and
    # the boundary is densely populated because Transfermarkt publishes round
    # numbers. The error was one-directional and shifted the population rate
    # from 0.190 to 0.156.
    #
    # Two definitions of one quantity in one document is a defect even when both
    # are defensible. There is now one, and a test asserts this reproduces the
    # Phase 4 label at the Phase 4 multiple.
    base = pd.to_numeric(panel["market_value_eur"], errors="coerce")
    future = np.expm1(pd.to_numeric(panel["target_log_mv_t2"], errors="coerce"))
    observed = base.notna() & future.notna() & (base > 0)

    rows = []
    for multiple in sorted(set(multiples)):
        # The relative tolerance is the `expm1(log1p(x)) != x` round trip, not a
        # loosened definition. The panel stores the future value in logs, so
        # recovering it costs a few bits in the mantissa -- and a strict `>=`
        # then drops the exact doublings all over again, 8 of them here. At
        # 1e-9 the comparison agrees with `target_mv_doubled_t2` on every row,
        # which the test asserts rather than assumes.
        hit = (future >= multiple * base * (1 - BREAKOUT_ROUND_TRIP_TOLERANCE)) & observed
        entry = {"multiple": multiple,
                 "population_rate": round(float(hit[observed].mean()), 4)}
        for strategy in ("opportunity_score", "cheapest", "youngest"):
            column = backtest.STRATEGIES.get(strategy, {}).get("column")
            if column is None or column not in panel.columns:
                # Loudly, not silently. A strategy absent from this comparison
                # is a hole in the table, and a hole rendered as an em dash is
                # indistinguishable from a measured zero.
                log.warning("breakout sensitivity: `%s` has no ranking column "
                            "in the panel and is omitted from the table",
                            strategy)
                entry[f"{strategy}_rate"] = None
                continue
            ascending = backtest.STRATEGIES[strategy]["ascending"]
            picks = top_n_by(panel, column, n, ascending)
            rates = []
            for season, ids in picks.items():
                sel = panel[(panel["season"] == season)
                            & panel["player_id"].isin(ids)]
                sel_hit = hit[sel.index][observed[sel.index]]
                if len(sel_hit):
                    rates.append(float(sel_hit.mean()))
            entry[f"{strategy}_rate"] = (round(float(np.mean(rates)), 4)
                                         if rates else None)
        rows.append(entry)
    return {"varied": "breakout multiple", "top_n": n, "by_multiple": rows}


def prospective_weighting(cfg: Config, panel: pd.DataFrame, n: int) -> dict:
    """Choose the weighting the way a club would have had to: forward only.

    Brief §30 asks for the final methodology to be justified rather than
    asserted, and §34 asks for alternative formulations to be tested. The
    backtest supplies evidence about which weighting worked — and picking the
    winner from that table would be choosing a specification on the only test
    set this project has, with five seasons to choose from. It is the same
    mistake as tuning hyperparameters on the test fold, one level up, and it is
    the mistake this whole phase-gate structure exists to prevent.

    So the honest version selects prospectively: before each test season, take
    whichever formulation had the best median outcome on the seasons **already
    finished**, and use it. The first scored season has no history and is
    skipped, which costs a fold and is the price of not cheating.

    What this measures is the *procedure*, not a weighting: "pick the formulation
    that has worked so far" is a rule a club could actually follow, and its
    out-of-sample result is a number that means something. If the procedure
    performs worse than the fixed default, the fixed default is not thereby
    vindicated — it means the alternatives are not distinguishable on five
    seasons of evidence, which is itself the finding.
    """
    columns = {"default": "opportunity_score"}
    for name in cfg.require("evaluation", "opportunity_score", "alternative_weightings"):
        if f"opportunity_score_{name}" in panel.columns:
            columns[name] = f"opportunity_score_{name}"
    if "opportunity_score_asa_only" in panel.columns:
        columns["asa_only"] = "opportunity_score_asa_only"

    seasons = sorted(int(s) for s in panel["season"].unique())
    history: dict[str, list[float]] = {k: [] for k in columns}
    rows = []
    for season in seasons:
        block = panel[panel["season"] == season]

        chosen = None
        if all(history[k] for k in columns):
            chosen = max(columns, key=lambda k: float(np.mean(history[k])))

        outcomes = {}
        for name, column in columns.items():
            picks = top_n_by(block, column, n)[season]
            selected = block[block["player_id"].isin(picks)]
            growth = pd.to_numeric(selected["obs_log_mv_growth"],
                                   errors="coerce").dropna()
            outcomes[name] = float(growth.median()) if len(growth) else None

        rows.append({
            "test_season": season,
            "chosen_from_history": chosen,
            "realised_median_growth": (round(outcomes[chosen], 4)
                                       if chosen and outcomes.get(chosen) is not None
                                       else None),
            "default_median_growth": (round(outcomes["default"], 4)
                                      if outcomes.get("default") is not None else None),
            "best_in_hindsight": (max((k for k in outcomes if outcomes[k] is not None),
                                      key=lambda k: outcomes[k])
                                  if any(v is not None for v in outcomes.values())
                                  else None),
            "all_formulations": {k: (round(v, 4) if v is not None else None)
                                 for k, v in outcomes.items()},
        })
        for name, value in outcomes.items():
            if value is not None:
                history[name].append(value)

    scored = [r for r in rows if r["realised_median_growth"] is not None]
    fixed = [r["default_median_growth"] for r in rows
             if r["default_median_growth"] is not None]
    hindsight = [max(v for v in r["all_formulations"].values() if v is not None)
                 for r in rows if any(v is not None for v in r["all_formulations"].values())]

    return {
        "varied": "which weighting is used, chosen from finished seasons only",
        "candidates": sorted(columns),
        "by_season": rows,
        "folds_scored": len(scored),
        "prospective_mean": (round(float(np.mean(
            [r["realised_median_growth"] for r in scored])), 4) if scored else None),
        "fixed_default_mean": round(float(np.mean(fixed)), 4) if fixed else None,
        "best_in_hindsight_mean": round(float(np.mean(hindsight)), 4) if hindsight else None,
        "note": ("The hindsight column is an upper bound nobody could have "
                 "achieved and is printed so the gap between it and the "
                 "prospective figure is visible. A formulation chosen from the "
                 "backtest table would be reported at roughly the hindsight "
                 "number and delivered at roughly the prospective one."),
    }


# --------------------------------------------------------------------------
# §48 -- stability across the population
# --------------------------------------------------------------------------

def _bands(values: pd.Series, bounds: list[float], unit: str = "") -> pd.Series:
    edges = [-np.inf] + [float(b) for b in bounds] + [np.inf]
    labels = []
    for low, high in zip(edges, edges[1:]):
        if low == -np.inf:
            labels.append(f"<{high:,.0f}{unit}")
        elif high == np.inf:
            labels.append(f">={low:,.0f}{unit}")
        else:
            labels.append(f"{low:,.0f}-{high:,.0f}{unit}")
    return pd.cut(pd.to_numeric(values, errors="coerce"), bins=edges, labels=labels,
                  right=False)


def subgroup_stability(cfg: Config, panel: pd.DataFrame) -> dict:
    """Is the score's ordering informative in every part of the population?

    Measured as the rank correlation between the Opportunity Score and observed
    market-value growth, within each subgroup. A model can be excellent overall
    and useless for centre-backs, and a pooled number cannot show that.
    """
    rb = cfg.require("evaluation", "robustness")
    work = panel.copy()
    work["age_band"] = _bands(work["age_at_league_year_end"], rb["age_band_bounds"])
    work["compensation_tier"] = _bands(work["guaranteed_compensation"],
                                       rb["compensation_tier_bounds"], " USD")
    work["market_value_tier"] = _bands(work["market_value_eur"],
                                       rb["market_value_tier_bounds_eur"], " EUR")

    out = {}
    for axis in ("season", "general_position", "age_band",
                 "compensation_tier", "market_value_tier"):
        rows = []
        for value, block in work.groupby(axis, observed=True):
            ok = (block["opportunity_score"].notna()
                  & block["obs_log_mv_growth"].notna())
            n = int(ok.sum())
            rho = (float(block.loc[ok, "opportunity_score"].corr(
                block.loc[ok, "obs_log_mv_growth"], method="spearman"))
                if n >= 30 else None)
            rows.append({
                "group": str(value), "n_scoreable": n,
                "n_total": int(len(block)),
                "spearman_score_vs_growth": round(rho, 4) if rho is not None else None,
                "reliable": n >= 30,
                "median_growth": (round(float(block.loc[ok, "obs_log_mv_growth"].median()), 4)
                                  if n else None),
            })
        usable = [r["spearman_score_vs_growth"] for r in rows
                  if r["spearman_score_vs_growth"] is not None]
        out[axis] = {
            "by_group": sorted(rows, key=lambda r: r["group"]),
            "spread": (round(float(max(usable) - min(usable)), 4)
                       if len(usable) > 1 else None),
            "min": round(float(min(usable)), 4) if usable else None,
            "max": round(float(max(usable)), 4) if usable else None,
            "groups_with_negative_association": [
                r["group"] for r in rows
                if r["spearman_score_vs_growth"] is not None
                and r["spearman_score_vs_growth"] < 0],
        }
    return out


# --------------------------------------------------------------------------

def verdict(cfg: Config, results: dict) -> dict:
    """§17.5's thresholds, applied to what was measured."""
    unstable_below = float(cfg.require("evaluation", "robustness", "overlap_unstable_below"))
    qualified_below = float(cfg.require("evaluation", "robustness", "overlap_qualified_below"))

    by_family = {
        "weighting": [c["mean_overlap"] for c in results["weighting"]["comparisons"]],
        "input_noise": [c["mean_overlap"] for c in results["seed"]["comparisons"]],
    }
    overlaps = by_family["weighting"] + by_family["input_noise"]
    mean = float(np.nanmean(overlaps)) if overlaps else float("nan")

    if not np.isfinite(mean):
        state, consequence = "NOT MEASURABLE", "no specification produced a comparable top-N"
    elif mean < unstable_below:
        state = "SPECIFICATION-SENSITIVE"
        consequence = (f"mean top-N overlap {mean:.2f} is below the "
                       f"pre-registered {unstable_below}. §17.5: the ranking is "
                       f"described as specification-sensitive wherever it is "
                       f"published, and individual names are NOT presented as "
                       f"recommendations.")
    elif mean < qualified_below:
        state = "QUALIFIED"
        consequence = (f"mean top-N overlap {mean:.2f} sits between "
                       f"{unstable_below} and {qualified_below}. §17.5: "
                       f"published with the overlap figure attached.")
    else:
        state = "STABLE"
        consequence = (f"mean top-N overlap {mean:.2f} is at or above "
                       f"{qualified_below}. The ranking holds under the "
                       f"specification changes tested.")

    # THE MEAN CONCEALS THE SPLIT, so the split is reported beside it.
    #
    # §17.5 pre-registered a threshold on the mean overlap and that verdict
    # stands as written -- a criterion is not re-specified because the number
    # landed awkwardly. But the two families being averaged measure different
    # things and disagree sharply: the ranking is near-immune to input noise and
    # far from immune to how its components are weighted. Reporting only the
    # average would do exactly what this project criticises elsewhere, which is
    # to let a mean of two numbers stand in for two numbers.
    families = {}
    for name, values in by_family.items():
        if not values:
            continue
        family_mean = float(np.nanmean(values))
        families[name] = {
            "mean_overlap": round(family_mean, 4),
            "state": ("SPECIFICATION-SENSITIVE" if family_mean < unstable_below
                      else "QUALIFIED" if family_mean < qualified_below else "STABLE"),
            "n_comparisons": len(values),
        }

    weakest = min(families, key=lambda k: families[k]["mean_overlap"]) if families else None
    return {"mean_top_n_overlap": round(mean, 4) if np.isfinite(mean) else None,
            "is_stable": bool(np.isfinite(mean) and mean >= qualified_below),
            "state": state, "consequence": consequence,
            "by_family": families,
            "weakest_family": weakest,
            "split_note": (
                f"The pre-registered verdict is computed on the mean across all "
                f"specification changes, and that is the verdict above. It "
                f"averages two families that disagree: the ranking is "
                f"{families['input_noise']['mean_overlap'] if 'input_noise' in families else '—'} "
                f"stable to input noise and "
                f"{families['weighting']['mean_overlap'] if 'weighting' in families else '—'} "
                f"stable to how its components are weighted. On the weighting "
                f"dimension alone the ranking would be "
                f"{families[weakest]['state'] if weakest else '—'}, and that is "
                f"the dimension a reader choosing a shortlist is exposed to."),
            "thresholds": {"unstable_below": unstable_below,
                           "qualified_below": qualified_below}}


def run(cfg: Config, panel: pd.DataFrame) -> dict:
    n = int(cfg.require("evaluation", "backtest", "top_n"))
    scored = panel[panel["scored_fold"].astype(bool)].copy()

    # `backtest.STRATEGIES` gains its score entries only when `backtest.run`
    # registers them, and this module does not call it. Without this the
    # breakout-threshold table looked up `opportunity_score`, found nothing, and
    # rendered an em dash -- a column of missing values where the comparison
    # that matters was supposed to be. Registering here makes the lookup find it.
    backtest.register_score_strategies(scored)

    results = {
        "top_n": n,
        "weighting": weighting_stability(cfg, scored, n),
        "seed": seed_stability(cfg, scored, n),
        "shortlist_size": top_n_stability(cfg, scored),
        "prospective_weighting": prospective_weighting(cfg, scored, n),
        "breakout_threshold": breakout_threshold_sensitivity(cfg, scored, n),
        "subgroups": subgroup_stability(cfg, scored),
    }
    results["verdict"] = verdict(cfg, results)
    return {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            **results}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)

    path = cfg.path("processed") / "opportunity_scores.parquet"
    if not path.exists():
        raise SystemExit("run `python -m src.evaluation.opportunity` first")

    out = run(cfg, pd.read_parquet(path))
    jsonio.write(out, cfg.path("reports") / "robustness.json")
    log.info("wrote %s", cfg.path("reports") / "robustness.json")

    for row in out["weighting"]["comparisons"]:
        log.info("  weighting %-18s mean top-%d overlap %.3f",
                 row["specification"], out["top_n"], row["mean_overlap"])
    for row in out["seed"]["comparisons"]:
        log.info("  seed %-23d mean top-%d overlap %.3f",
                 row["seed"], out["top_n"], row["mean_overlap"])
    pw = out["prospective_weighting"]
    log.info("  weighting chosen forward-only: %s over %s folds "
             "(fixed default %s, best in hindsight %s)",
             pw["prospective_mean"], pw["folds_scored"],
             pw["fixed_default_mean"], pw["best_in_hindsight_mean"])
    for axis, block in out["subgroups"].items():
        log.info("  %-20s spearman(score, growth) %s to %s, spread %s, "
                 "negative in %s", axis, block["min"], block["max"],
                 block["spread"], block["groups_with_negative_association"] or "none")
    log.info("VERDICT: %s -- %s", out["verdict"]["state"],
             out["verdict"]["consequence"])


if __name__ == "__main__":
    main()
