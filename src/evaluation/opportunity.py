"""The Opportunity Score of brief §30 — an ordering, and not an expectation.

Brief §30 offers a formula and explicitly says not to adopt it automatically:

    P(breakout) × projected_future_value − estimated_acquisition_cost

Phase 5 turned "not automatically" into "not at all", and for a measured reason
rather than a stylistic one. The sale classifier's AUC of 0.775 is a usable
ordering; its Brier skill of **+0.041** over the base rate, and a calibration gap
reaching 0.180, mean the numbers attached to that ordering are not probabilities.
Multiply an uncalibrated probability by a projected value and the product is a
figure in dollars that no dollar backs. The second term is no better: acquisition
cost for an incoming player is not observable in this data, so it would have to
be assumed and the assumption would carry the result.

So METHODOLOGY §17.3 binds this module:

* the score is built on **within-season ranks**, and the classifier enters only
  as a rank;
* it is **not denominated in currency** and is never called expected surplus;
* **every component carries a provenance label** — observed / estimated /
  predicted / simulated / assumed;
* **alternative formulations are fitted and compared**, including the brief's
  own, so the reason for rejecting it is a measurement rather than an assertion;
* **no recommendation is published without its interval.**

Why ranks rather than z-scores
------------------------------

A rank is bounded, so no component can dominate the score because its units are
large or its tail is long — and these components have long tails: the normalised
conformal interval width has a median near ×12 and a 99th percentile past ×1,000.
A z-score composite would be that one column with decoration. Ranks are computed
**within season**, which also removes the league-wide compensation inflation that
would otherwise make later seasons score higher for no reason.

The coverage problem, stated rather than solved
-----------------------------------------------

Three of the five components need a market value, which exists for 59% of the
2019 population and 81% of the 2023 one — and §4.5 established that the tracked
subpopulation changed *character* across exactly these seasons. So the full score
is computable for a **non-random majority** of players, not for all of them.
A second formulation using only ASA-derived components is therefore scored
alongside it, covering everyone, and the difference between the two populations
is reported rather than papered over.

Usage:
    python -m src.evaluation.opportunity
"""

from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)


# Each component: the column it ranks, which direction is good, and the
# provenance label brief §30 requires wherever the score is displayed.
COMPONENTS: dict[str, dict] = {
    "value_growth_rank": {
        "column": "pred_log_mv_growth", "higher_is_better": True,
        "provenance": "predicted",
        "needs_market_value": True,
        "needs_transfermarkt": True,
        "label": "Predicted market-value growth to T+2",
        "note": "Model output. Out-of-sample; interval spans a factor of ~9 at "
                "90% and must be quoted with it.",
    },
    "sale_likelihood_rank": {
        "column": "score_sale_t2", "higher_is_better": True,
        "provenance": "predicted",
        "needs_market_value": False,
        # Needs no VALUATION and still needs the overlay: the sale target is
        # built from Transfermarkt transfer records. Calling a formulation
        # "ASA-only" because it avoided the valuation columns was exactly the
        # error this field exists to prevent.
        "needs_transfermarkt": True,
        "label": "Sale-likelihood ordering",
        "note": "RANK ONLY. The underlying score is not a calibrated "
                "probability (Brier skill +0.041) and is never displayed as a "
                "percentage.",
    },
    "undervaluation_rank": {
        "column": "mv_residual", "higher_is_better": False,
        "provenance": "estimated",
        "needs_market_value": True,
        "needs_transfermarkt": True,
        "label": "Undervaluation against performance-implied value",
        "note": "Residual from a model that sees no monetary feature. "
                "Estimated, not observed: it is a model's opinion about a "
                "price, not a price.",
    },
    "acquisition_cost_rank": {
        "column": "guaranteed_compensation", "higher_is_better": False,
        "provenance": "observed",
        "needs_market_value": False,
        "needs_transfermarkt": False,
        "label": "Current compensation (lower scores higher)",
        "note": "MLSPA-published guaranteed compensation, joined as of the "
                "prediction date. The only fully observed component -- and it "
                "is COMPENSATION, not an acquisition fee, which is not "
                "observable in this data.",
    },
    # -- Track 1 components. Present under the ASA-only tier, where every
    # -- market-value column above is absent.
    "comp_growth_rank": {
        "column": "pred_log_comp_growth", "higher_is_better": True,
        "provenance": "predicted",
        "needs_market_value": False,
        "needs_transfermarkt": False,
        "label": "Predicted compensation growth to T+2",
        "note": "Track 1 model output. A rising salary is a weaker proxy for "
                "rising value than a rising valuation, and it is the one "
                "available without the overlay.",
    },
    "comp_undervaluation_rank": {
        "column": "comp_residual", "higher_is_better": False,
        "provenance": "estimated",
        "needs_market_value": False,
        "needs_transfermarkt": False,
        "label": "Underpayment against performance-implied compensation",
        "note": "AGE-CONFOUNDED IN THE RAW. Against price alone this residual "
                "predicts appreciation in the OPPOSITE direction to the "
                "undervaluation story, because it is substantially an age "
                "proxy; the direction corrects once age is controlled. Read "
                "with §18.2, never on its own.",
    },
    "certainty_rank": {
        "column": "mv_interval_half_90", "higher_is_better": False,
        "provenance": "estimated",
        "needs_market_value": True,
        "needs_transfermarkt": True,
        "label": "Narrowness of the 90% prediction interval",
        "note": "Normalised conformal half-width. Estimated. Ranked rather "
                "than used as a level because its tail is extreme.",
    },
}

# A composite must combine at least this many components. Below it, whatever is
# left is a single ranking wearing a composite's name -- which is precisely how
# the overlay-off configuration came to return a pure cheapness ranking called
# the Opportunity Score. The published score declares five; the single-component
# formulations in `alternative_weightings` exist for comparison and are never
# published as the product.
MIN_COMPONENTS = 3

# Two formulations that survive when the market-value overlay does not, and the
# distinction between them is the whole reason `needs_transfermarkt` exists.
#
# The first version of this file had ONE alternative and called it "ASA-only"
# because it used no market-value column. Running the actual ASA-only tier
# showed it does not exist there: its sale-likelihood component is built from
# Transfermarkt TRANSFER records, which the overlay also supplies. A formulation
# named for a tier it cannot run in is a documentation defect, so there are now
# two, each named for what it actually needs.
#
# NO-VALUATION: avoids the valuation columns, still requires the overlay.
# Covers every player when the overlay is on, which is its purpose -- the full
# score covers a non-random 59-81%, and a recommendation system that silently
# drops the untracked players is making a selection it has not declared.
NO_VALUATION_COMPONENTS = ("sale_likelihood_rank", "acquisition_cost_rank")

# ASA-ONLY: Track 1 and observed compensation, and nothing else. This is the
# formulation that runs under `config.overlay_off.yaml`, which Phase 1 gate
# condition 2 requires to produce a complete deliverable on its own. §17.2
# permits Track 1 components because both Track 1 signals reached PASS; had
# they not, this formulation would not be allowed to exist.
ASA_ONLY_COMPONENTS = ("comp_growth_rank", "comp_undervaluation_rank",
                       "acquisition_cost_rank")

# The brief's own formula, built ONLY so its rejection is a measurement.
# Never published as a recommendation, never denominated for a reader.
BRIEF_FORMULA = "brief_expected_surplus"


def component_ranks(rows: pd.DataFrame) -> pd.DataFrame:
    """Within-season percentile ranks, one column per component.

    ``pct=True`` puts every component on 0-1 regardless of its units and tail,
    which is the point: a z-score composite of these columns would be the
    interval width and four rounding errors.
    """
    out = pd.DataFrame(index=rows.index)
    for name, spec in COMPONENTS.items():
        column = spec["column"]
        if column not in rows.columns:
            continue
        values = pd.to_numeric(rows[column], errors="coerce")
        if not spec["higher_is_better"]:
            values = -values
        out[name] = values.rank(pct=True)
    return out


def unavailable_components(rows: pd.DataFrame,
                           weights: dict[str, float]) -> list[str]:
    """Declared components whose source column is absent from ``rows``.

    A missing *value* and a missing *column* are different failures. The first
    means this player cannot be scored; the second means the formulation cannot
    be computed at all, and the two must not be handled the same way.
    """
    return [c for c in weights
            if c in COMPONENTS and COMPONENTS[c]["column"] not in rows.columns]


def score(rows: pd.DataFrame, weights: dict[str, float],
          require_all: bool = True) -> pd.Series:
    """Weighted mean of the component ranks, or nothing at all.

    **Two refusals, and they answer different questions.**

    ``require_all`` handles a missing *value*: a player lacking one component is
    left null rather than scored on the rest, because reweighting around his gap
    would put two players on two different scales in one ranking.

    The check above it handles a missing *column*, and it refuses outright. If a
    declared component does not exist in these rows, the formulation cannot be
    computed and an all-null Series is returned. It does not fall back to the
    components that happen to be present.

    That second refusal was added after the overlay-off configuration was found
    returning a **pure cheapness ranking under the name Opportunity Score** for
    every row. Four of the five components need Transfermarkt data; with the
    overlay disabled the weighted mean quietly renormalised onto acquisition
    cost alone. No error, no null, a fully populated column that meant something
    entirely different from what it was called.

    Labelling that degradation would not have been enough. A user still sees a
    ranked board, and a ranking still looks like the product. Refusing is what
    makes the limitation visible.
    """
    missing = unavailable_components(rows, weights)
    if missing:
        return pd.Series(np.nan, index=rows.index)

    ranks = component_ranks(rows)
    used = [c for c in weights if c in ranks.columns]
    if not used:
        return pd.Series(np.nan, index=rows.index)
    total = sum(weights[c] for c in used)
    weighted = sum(ranks[c] * weights[c] for c in used) / total
    if require_all:
        complete = ranks[used].notna().all(axis=1)
        weighted = weighted.where(complete)
    return weighted


def brief_expected_surplus(rows: pd.DataFrame) -> pd.Series:
    """`P(breakout) × projected_value − cost`, computed so it can be rejected.

    Two things are wrong with it and both are measured elsewhere in this
    project rather than asserted here:

    1. the probability is not calibrated (Brier skill +0.041), so the product
       is not an expectation of anything;
    2. `cost` has to stand in for an acquisition fee that this data does not
       observe, so guaranteed compensation is substituted and the substitution
       carries the result.

    It is scored in the backtest beside the rank composite. If it wins, that is
    a finding and this docstring is wrong. If it loses, the rejection is
    evidence rather than taste.
    """
    p = pd.to_numeric(rows.get("score_sale_t2"), errors="coerce")
    projected = np.expm1(pd.to_numeric(rows.get("pred_log_mv_t2"), errors="coerce"))
    cost = pd.to_numeric(rows.get("guaranteed_compensation"), errors="coerce")
    return p * projected - cost


def add_scores(cfg: Config, panel: pd.DataFrame) -> pd.DataFrame:
    """Every formulation, ranked within season, appended to the panel."""
    weights = dict(cfg.require("evaluation", "opportunity_score", "weights"))
    alternatives = dict(cfg.require("evaluation", "opportunity_score",
                                    "alternative_weightings"))
    out = panel.copy()

    def per_season(fn) -> pd.Series:
        return pd.concat([fn(block) for _, block in out.groupby("season")]
                         ).reindex(out.index)

    out["opportunity_score"] = per_season(lambda b: score(b, weights))
    for name, components in (("no_valuation", NO_VALUATION_COMPONENTS),
                             ("asa_only", ASA_ONLY_COMPONENTS)):
        out[f"opportunity_score_{name}"] = per_season(
            lambda b, c=components: score(b, {k: weights.get(k, 1.0) for k in c}))
    for name, alt in alternatives.items():
        out[f"opportunity_score_{name}"] = per_season(lambda b, a=alt: score(b, a))
    out[BRIEF_FORMULA] = per_season(brief_expected_surplus)
    return out


def coverage(panel: pd.DataFrame) -> dict:
    """Who can be scored, and who cannot. §17.3's honesty requirement."""
    rows = []
    for season, block in panel.groupby("season"):
        entry = {"season": int(season), "population": int(len(block))}
        for column in ("opportunity_score", "opportunity_score_no_valuation",
                       "opportunity_score_asa_only"):
            if column in block.columns:
                entry[f"scoreable_{column}"] = round(
                    float(block[column].notna().mean()), 4)
        # When the overlay is off there is no full score at all, and comparing
        # a scoreable set against an empty one would print two identical means.
        reference = ("opportunity_score" if block["opportunity_score"].notna().any()
                     else "opportunity_score_asa_only")
        entry["coverage_reference"] = reference
        scored = block[block[reference].notna()]
        unscored = block[block[reference].isna()]
        # WHO is excluded matters more than how many, because §4.5 established
        # the tracked population is not a random sample of the whole one.
        for c in ("age_at_league_year_end", "guaranteed_compensation",
                  "minutes_played"):
            if c in block.columns and len(scored) and len(unscored):
                entry[f"mean_{c}_scoreable"] = round(float(
                    pd.to_numeric(scored[c], errors="coerce").mean()), 2)
                entry[f"mean_{c}_unscoreable"] = round(float(
                    pd.to_numeric(unscored[c], errors="coerce").mean()), 2)
        rows.append(entry)
    return {"by_season": rows}


def component_correlations(panel: pd.DataFrame) -> list[dict]:
    """Do the components say different things, or the same thing five times?

    A score whose components correlate at 0.9 is one component with a committee.
    Reported so a reader can see how much independent information the weighting
    is actually combining.
    """
    ranks = pd.concat([component_ranks(b) for _, b in panel.groupby("season")])
    out = []
    columns = list(ranks.columns)
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            both = ranks[a].notna() & ranks[b].notna()
            if both.sum() < 100:
                continue
            out.append({"a": a, "b": b, "n": int(both.sum()),
                        "spearman": round(float(
                            ranks.loc[both, a].corr(ranks.loc[both, b],
                                                    method="spearman")), 4)})
    return sorted(out, key=lambda d: -abs(d["spearman"]))


def component_manifest(cfg: Config) -> list[dict]:
    """The §30 provenance table, generated from the same dict the score uses.

    Written from the definitions rather than transcribed, so a component cannot
    be added to the score without appearing in its own labelling.
    """
    weights = dict(cfg.require("evaluation", "opportunity_score", "weights"))
    return [{"component": name, "weight": weights.get(name),
             "column": spec["column"],
             "direction": "higher is better" if spec["higher_is_better"]
                          else "lower is better",
             "provenance": spec["provenance"],
             "requires_market_value": spec["needs_market_value"],
             "requires_transfermarkt": spec["needs_transfermarkt"],
             "in_default_score": name in weights,
             "label": spec["label"], "note": spec["note"]}
            for name, spec in COMPONENTS.items()]


def refusals(cfg: Config, panel: pd.DataFrame) -> dict:
    """Which formulations cannot be computed here, and what remains that can.

    Written to be read by someone who ran the pipeline and got no ranking. It
    names the missing components, says why the score is withheld rather than
    approximated, and lists what this configuration *does* produce -- so the
    output reads as a tier that works up to a stated boundary rather than one
    that failed.
    """
    weights = dict(cfg.require("evaluation", "opportunity_score", "weights"))
    missing = unavailable_components(panel, weights)
    if not missing:
        return {"refused": False, "formulations_withheld": []}

    return {
        "refused": True,
        "missing_components": missing,
        "missing_columns": [COMPONENTS[c]["column"] for c in missing],
        "components_available": [c for c in weights if c not in missing],
        "minimum_components": MIN_COMPONENTS,
        "why": (
            "The Opportunity Score is withheld, not approximated. "
            f"{len(missing)} of its {len(weights)} components have no source "
            "column in this configuration, and every one of them needs the "
            "Transfermarkt market-value overlay. Computing the weighted mean "
            "from the remainder would renormalise onto acquisition cost and "
            "return a cheapness ranking under the Opportunity Score's name -- "
            "which is a different quantity, not a degraded one. Labelling that "
            "would not help: a user still sees a ranked board, and a ranking "
            "still looks like the product."),
        "what_this_tier_is_for": (
            "The ASA-only tier is a licensing hedge and a demonstration that "
            "the pipeline stands alone through the analysis. It was never meant "
            "to ship an opportunity ranking with no market-value inputs."),
        "what_it_still_produces": [
            "the full data-quality report, identity map and survivorship analysis",
            "the point-in-time panel, feature registry and leakage audit",
            "Track 1 end to end: compensation at T+2, its naive baselines, "
            "rolling-origin validation and calibrated intervals",
            "the growth-target comparison, which is a Track 1 result and needs "
            "no valuation",
            "the undervaluation signal tests on the compensation residual",
            "the `asa_only` formulation, whose three components all exist here "
            "-- reported separately, and measured at +0.104 median log growth "
            "against +0.876 for picking cheap players",
        ],
    }


def run(cfg: Config, panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    scored = add_scores(cfg, panel)
    in_folds = scored[scored["scored_fold"].astype(bool)]
    return scored, {
        "refusal": refusals(cfg, panel),
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "formulation": (
            "Weighted mean of within-season percentile ranks. NOT an expected "
            "surplus and not denominated in currency: brief §30's product form "
            "requires a calibrated probability, and Phase 5 measured this "
            "classifier's Brier skill at +0.041 over the base rate. The output "
            "is an ORDERING."),
        "uses_calibrated_probability": False,
        "components": component_manifest(cfg),
        "alternative_weightings": dict(cfg.require(
            "evaluation", "opportunity_score", "alternative_weightings")),
        "no_valuation_components": list(NO_VALUATION_COMPONENTS),
        "asa_only_components": list(ASA_ONLY_COMPONENTS),
        "tier_note": (
            "`no_valuation` uses no market-value column and still requires the "
            "Transfermarkt overlay, because its sale-likelihood component is "
            "built from transfer records. `asa_only` is the formulation that "
            "runs with the overlay disabled, which Phase 1 gate condition 2 "
            "requires. Every component declares both dependencies."),
        "coverage": coverage(in_folds),
        "component_correlations": component_correlations(in_folds),
        "interval_requirement": (
            "§17.3: no recommendation is published without its interval. The "
            "panel carries both flavours -- the constant-width one Phase 5 "
            "validated at a readable size, and the per-row normalised one that "
            "can rank certainty and whose tail is extreme."),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)

    path = cfg.path("processed") / "oos_predictions.parquet"
    if not path.exists():
        raise SystemExit("run `python -m src.evaluation.oos` first")

    scored, summary = run(cfg, pd.read_parquet(path))
    out = cfg.path("processed") / "opportunity_scores.parquet"
    scored.to_parquet(out, index=False)
    jsonio.write(summary, cfg.path("reports") / "opportunity_score.json")
    log.info("wrote %s and %s", out, cfg.path("reports") / "opportunity_score.json")

    refusal = summary["refusal"]
    if refusal["refused"]:
        log.warning("OPPORTUNITY SCORE WITHHELD -- %s", refusal["why"])
        log.warning("  missing components: %s",
                    ", ".join(refusal["missing_components"]))
        log.warning("  %s", refusal["what_this_tier_is_for"])
        for line in refusal["what_it_still_produces"]:
            log.warning("    still produced: %s", line)
        return

    for row in summary["coverage"]["by_season"]:
        log.info("  %d: %d players, full %.0f%%, no-valuation %.0f%%, "
                 "ASA-only %.0f%% (vs %s: scoreable mean comp %s, "
                 "unscoreable %s)",
                 row["season"], row["population"],
                 100 * (row.get("scoreable_opportunity_score") or 0),
                 100 * (row.get("scoreable_opportunity_score_no_valuation") or 0),
                 100 * (row.get("scoreable_opportunity_score_asa_only") or 0),
                 row.get("coverage_reference"),
                 row.get("mean_guaranteed_compensation_scoreable"),
                 row.get("mean_guaranteed_compensation_unscoreable"))
    log.info("component rank correlations (top 3): %s",
             summary["component_correlations"][:3])


if __name__ == "__main__":
    main()
