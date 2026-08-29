"""Is the significant-transfer target adequately powered? A pre-registered check.

DISCOVERY section 9.2 flagged this before any model existed: 47 outbound moves at
or above €5m across eleven seasons is roughly four a season, and a temporal split
leaves a handful of positives per test fold. The brief is explicit about what to
do with that — *"Do not force conclusions when sample sizes are inadequate"* —
so this check runs first, states a verdict per candidate threshold, and is
willing to return a failure.

The check is run BEFORE the threshold is chosen, and the threshold is chosen from
its output. Running it afterwards would make it a justification rather than a
test.

How power is measured
---------------------

The classifier's job here is **ranking**, not calibrated probability at a fixed
cut-point: a sporting director wants the shortlist ordered, and the business
evaluation in brief section 29 is a top-N exercise. The natural power question is
therefore how precisely AUC can be estimated in the smallest test fold, which
Hanley and McNeil's variance gives in closed form from the positive and negative
counts alone. A fold whose 95% interval on AUC spans 0.5 cannot distinguish a
useful model from a coin flip, whatever the point estimate says.

A second, cruder bound is reported alongside: the classical **ten events per
predictor** rule, which bounds how many features the smallest TRAINING fold can
support before the coefficients are fitting noise.

Both are stated per fold rather than pooled, because pooling is what hides the
problem: eleven seasons of positives look adequate in aggregate and are not
adequate in any fold a temporal validation would actually use.

Usage:
    python -m src.features.target_power
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path

import pandas as pd

from src.features.pit import annotate_transfers
from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

# Fee thresholds to evaluate, in EUR. Spans the range DISCOVERY section 9.2
# considered: the observed median, the recommended €1m, and the €5m figure that
# motivated the concern.
CANDIDATE_THRESHOLDS_EUR = (0.0, 500_000.0, 1_000_000.0, 2_000_000.0, 5_000_000.0)

# The AUC a model would have to reach to be worth deploying as a shortlist
# ranker. Power is expressed as the precision with which THIS value could be
# distinguished from chance, not as the precision at some optimistic value.
REFERENCE_AUC = 0.70

# A fold passes when the 95% interval on AUC is no wider than this on each side.
# 0.10 is chosen so the interval around 0.70 stays clear of 0.5: an interval
# that includes chance cannot support a claim of ranking skill.
MAX_AUC_HALF_WIDTH = 0.10

# Classical minimum events per predictor for a logistic fit.
EVENTS_PER_PREDICTOR = 10

# Primary horizon. DISCOVERY section 5.1 recommends T+2 as Track 2's primary
# because T+3 has three cohorts; the check reports both.
HORIZONS = (2, 3)


def auc_standard_error(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley--McNeil standard error of an AUC estimate.

    Depends only on the class counts and the AUC being tested, which is what
    makes it usable before a model exists.
    """
    if n_pos < 1 or n_neg < 1:
        return float("inf")
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    var = (auc * (1 - auc)
           + (n_pos - 1) * (q1 - auc**2)
           + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)
    return math.sqrt(max(var, 0.0))


def in_window_fees(cfg: Config, panel: pd.DataFrame, interim: Path,
                   horizon: int) -> pd.DataFrame:
    """Every fee-bearing move that falls wholly inside some prediction window.

    This — not a player's whole transfer history — is the event population the
    target is built from, and therefore the one a threshold has to be justified
    against. A population player's pre-MLS move from one European club to
    another is in the source table and is not something this project is ever
    asked to predict; including it would justify a threshold against a
    different market.

    Returned at (feature season, player) grain with the largest in-window fee,
    which is what the significant-transfer label thresholds.
    """
    tr = annotate_transfers(cfg, pd.read_parquet(interim / "tm_transfers.parquet"))
    tr = tr[tr["player_id"].isin(set(panel["tm_player_id"].dropna()))]
    by_player = {pid: g for pid, g in tr.groupby("player_id")}

    rows = []
    empty = tr.iloc[:0]
    scope = panel[panel["in_population"]
                  & panel[f"horizon_reached_t{horizon}"]
                  & panel["tm_player_id"].notna()]
    for season, tm_id, P in zip(scope["season"], scope["tm_player_id"],
                                scope["prediction_date"]):
        # A matched player with no transfer rows is a NEGATIVE, not an absence.
        # Skipping him -- as this did until the Phase 4 gate review -- computed
        # the base rate over players who transferred at some point, and every
        # power verdict below was therefore measured against the wrong
        # denominator.
        g = by_player.get(tm_id, empty)
        H = P + pd.DateOffset(years=horizon)
        inside = (g["event_earliest"] > P) & (g["event_latest"] <= H)
        fees = pd.to_numeric(g.loc[inside, "transfer_fee"], errors="coerce")
        paid = fees[fees > 0]
        rows.append({
            "season": int(season),
            "tm_player_id": tm_id,
            "moves_in_window": int(inside.sum()),
            "fee_bearing_in_window": int(len(paid)),
            "max_fee_eur": float(paid.max()) if len(paid) else float("nan"),
        })
    return pd.DataFrame(rows)


def fee_distribution(events: pd.DataFrame) -> dict:
    """The observed in-window fee distribution, which sets what a threshold means.

    Brief section 17: *"The threshold must be justified by the actual observed
    distribution."*
    """
    paid = events["max_fee_eur"].dropna()
    return {
        "prediction_points_with_target_defined": int(len(events)),
        "with_a_move_in_window": int((events["moves_in_window"] > 0).sum()),
        "with_a_fee_bearing_move": int(len(paid)),
        "with_a_zero_or_undisclosed_move_only": int(
            ((events["moves_in_window"] > 0) & (events["fee_bearing_in_window"] == 0)).sum()),
        "quantiles_eur": {
            f"p{int(q * 100)}": round(float(paid.quantile(q)), 0)
            for q in (0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
        } if len(paid) else {},
        "max_eur": round(float(paid.max()), 0) if len(paid) else None,
    }


def rolling_origin_folds(seasons: list[int], min_train: int = 4) -> list[dict]:
    """Expanding-window folds: train on seasons <= S, test on S+1.

    The same structure Phase 5 will validate under. Counting positives against
    any other split would answer a question nobody is going to ask.
    """
    folds = []
    for i in range(min_train, len(seasons)):
        folds.append({
            "train_seasons": seasons[:i],
            "test_season": seasons[i],
        })
    return folds


def positives_by_season(events: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Per feature season: rows where the target is DEFINED, and how many are positive.

    The denominator is deliberately the set of prediction points whose target
    exists — in population, horizon reached, and matched to Transfermarkt. An
    unmatched player cannot be observed moving, so counting him as a negative
    would dilute the base rate with rows the label never described. That makes
    the rate here higher than the population rate, and the gap is itself a
    coverage statement rather than a modelling one.
    """
    is_pos = events["max_fee_eur"] >= threshold if threshold > 0 else \
        events["max_fee_eur"].notna()
    return (events.assign(positive=is_pos.fillna(False))
            .groupby("season")
            .agg(n=("tm_player_id", "size"), positives=("positive", "sum"))
            .reset_index()
            .astype({"season": int, "n": int, "positives": int}))


def evaluate_threshold(counts: pd.DataFrame) -> dict:
    """Verdict for one threshold, from the fold with the least evidence."""
    seasons = counts["season"].tolist()
    folds = rolling_origin_folds(seasons)
    if not folds:
        return {"verdict": "FAIL", "reason": "too few seasons to form a fold",
                "folds": []}

    by_season = counts.set_index("season")
    detail = []
    for f in folds:
        test = by_season.loc[f["test_season"]]
        train = by_season.loc[f["train_seasons"]]
        n_pos, n = int(test["positives"]), int(test["n"])
        se = auc_standard_error(REFERENCE_AUC, n_pos, n - n_pos)
        half = 1.96 * se
        detail.append({
            "test_season": int(f["test_season"]),
            "train_seasons": [int(s) for s in f["train_seasons"]],
            "train_positives": int(train["positives"].sum()),
            "test_n": n,
            "test_positives": n_pos,
            "test_positive_rate": round(n_pos / n, 4) if n else 0.0,
            "auc_ci95_half_width": round(half, 4) if half != float("inf") else None,
            "auc_ci95_at_0_70": (
                [round(REFERENCE_AUC - half, 3), round(min(1.0, REFERENCE_AUC + half), 3)]
                if half != float("inf") else None),
            "predictors_supported": int(train["positives"].sum() // EVENTS_PER_PREDICTOR),
            "fold_passes": half != float("inf") and half <= MAX_AUC_HALF_WIDTH,
        })

    passing = [d for d in detail if d["fold_passes"]]
    worst = min(detail, key=lambda d: d["test_positives"])
    verdict = "PASS" if len(passing) == len(detail) else (
        "MARGINAL" if passing else "FAIL")
    return {
        "verdict": verdict,
        "folds_passing": len(passing),
        "folds_total": len(detail),
        "total_positives": int(counts["positives"].sum()),
        "worst_fold": worst,
        "min_predictors_supported": min(d["predictors_supported"] for d in detail),
        "folds": detail,
    }


def run(cfg: Config) -> dict:
    processed = cfg.path("processed")
    interim = cfg.path("interim")
    panel = pd.read_parquet(processed / "prediction_points.parquet")

    results = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "overlay_enabled": cfg.overlay_enabled,
        "reference_auc": REFERENCE_AUC,
        "max_auc_half_width": MAX_AUC_HALF_WIDTH,
        "events_per_predictor": EVENTS_PER_PREDICTOR,
        "fee_distribution": None,
        "by_horizon": {},
    }
    if not cfg.overlay_enabled:
        log.warning("overlay disabled -- no transfer data, no power check to run")
        results["note"] = ("Transfermarkt overlay disabled. The significant-transfer "
                           "target does not exist in the ASA-only tier; Track 1 is "
                           "unaffected.")
        return results

    results["fee_distribution"] = {}
    for horizon in HORIZONS:
        events = in_window_fees(cfg, panel, interim, horizon)
        results["fee_distribution"][f"t{horizon}"] = fee_distribution(events)
        per_threshold = {}
        for threshold in CANDIDATE_THRESHOLDS_EUR:
            counts = positives_by_season(events, threshold)
            per_threshold[f"{int(threshold)}"] = {
                "threshold_eur": threshold,
                "by_season": counts.to_dict("records"),
                **evaluate_threshold(counts),
            }
        results["by_horizon"][f"t{horizon}"] = per_threshold

    # Coverage caveat, computed rather than asserted: the target is undefined
    # for an unmatched player, and match rates rise steeply across the panel.
    pop = panel[panel["in_population"] & panel["horizon_reached_t2"]]
    results["target_definable_share_by_season"] = {
        str(int(s)): round(float(g["tm_player_id"].notna().mean()), 4)
        for s, g in pop.groupby("season")
    }
    return results


def render(cfg: Config, res: dict) -> str:
    L = [
        "# Transfer-Target Power Check",
        "",
        f"Generated: {res['generated_at']}",
        "",
        "DISCOVERY.md §9.2 raised this before any model existed: at a €5m "
        "threshold the significant-transfer target has roughly four positives a "
        "season, and a temporal split leaves a handful per test fold. This check "
        "decides the threshold rather than defending one already chosen, and it "
        "is allowed to conclude that no threshold works.",
        "",
        "**How power is measured.** The classifier's job is ranking a shortlist, "
        f"so the question is how precisely AUC could be estimated at a reference "
        f"value of {res['reference_auc']:.2f} in each test fold — which Hanley–"
        "McNeil's variance gives from the class counts alone, before any model "
        "exists. A fold passes when the 95% interval half-width is at most "
        f"{res['max_auc_half_width']:.2f}, so the interval stays clear of 0.5. "
        f"The {res['events_per_predictor']}-events-per-predictor rule bounds how "
        "many features the training side can carry.",
        "",
    ]
    if res.get("note"):
        L += [res["note"], ""]
        return "\n".join(L)

    fd = res["fee_distribution"]["t2"]
    L += [
        "## The observed in-window fee distribution",
        "",
        "Brief §17: *the threshold must be justified by the actual observed "
        "distribution.* This is the T+2 window population — every prediction "
        "point whose target is defined, and the largest fee-bearing move that "
        "falls wholly inside its two-year window. A population player's earlier "
        "move between two European clubs is in the source table and is not "
        "something this project is asked to predict, so it is not in here.",
        "",
        "| Quantity | Value |",
        "| --- | ---: |",
        f"| Prediction points with the target defined | "
        f"{fd['prediction_points_with_target_defined']:,} |",
        f"| … with any move inside the window | {fd['with_a_move_in_window']:,} |",
        f"| … with a fee-bearing move | {fd['with_a_fee_bearing_move']:,} |",
        f"| … with only zero/undisclosed moves (censored, not free) | "
        f"{fd['with_a_zero_or_undisclosed_move_only']:,} |",
    ]
    for q, v in fd["quantiles_eur"].items():
        L.append(f"| Largest in-window fee, {q} | €{v:,.0f} |")
    if fd["max_eur"] is not None:
        L.append(f"| Largest observed | €{fd['max_eur']:,.0f} |")
    L.append("")

    for hz, per_threshold in res["by_horizon"].items():
        L += [
            f"## Horizon {hz.upper().replace('T', 'T+')}",
            "",
            "| Threshold | Positives (all seasons) | Folds passing | Worst fold | Positives there | AUC 95% CI at 0.70 | Predictors supported | Verdict |",
            "| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |",
        ]
        for r in per_threshold.values():
            w = r["worst_fold"]
            ci = ("—" if w["auc_ci95_at_0_70"] is None
                  else f"[{w['auc_ci95_at_0_70'][0]:.2f}, {w['auc_ci95_at_0_70'][1]:.2f}]")
            label = "any fee > 0" if r["threshold_eur"] == 0 else f"€{r['threshold_eur']:,.0f}"
            L.append(f"| {label} | {r['total_positives']} | "
                     f"{r['folds_passing']}/{r['folds_total']} | {w['test_season']} | "
                     f"{w['test_positives']} | {ci} | "
                     f"{r['min_predictors_supported']} | **{r['verdict']}** |")
        L.append("")

    L += [
        "## The denominator, and what it excludes",
        "",
        "The target is undefined for a player with no Transfermarkt record: he "
        "cannot be observed moving, so counting him as a negative would dilute "
        "the base rate with rows the label never described. The rates above are "
        "therefore over matched players only — and match coverage is not flat "
        "across the panel, which is a coverage statement about the early folds "
        "rather than a modelling one.",
        "",
        "| Feature season | Share of the population with the target definable |",
        "| --- | ---: |",
    ]
    for season, share in res.get("target_definable_share_by_season", {}).items():
        L.append(f"| {season} | {100 * share:.0f}% |")

    L += [
        "",
        "## Reading this",
        "",
        "*Predictors supported* is the smallest training fold's positive count "
        "divided by ten. Where it reads 0 or 1, the target cannot carry a "
        "multivariate model at all — not a weak one, none — and any coefficient "
        "table produced from it would be describing noise.",
        "",
        "A **PASS** means every fold's AUC interval stays clear of chance. "
        "**MARGINAL** means some folds do and some do not, so a headline AUC "
        "would be an average over folds that mean different things. **FAIL** "
        "means no fold supports the claim.",
        "",
    ]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)

    res = run(cfg)
    reports = cfg.path("reports")
    (reports / "transfer_target_power.md").write_text(render(cfg, res), encoding="utf-8")
    (reports / "transfer_target_power.json").write_text(
        jsonio.dumps(res), encoding="utf-8")

    for hz, per_threshold in res.get("by_horizon", {}).items():
        for r in per_threshold.values():
            w = r["worst_fold"]
            log.info("%s  threshold %-10s %-8s  total_pos=%-4d worst fold %d has "
                     "%d positives, supports %d predictors",
                     hz, f"EUR{int(r['threshold_eur']):,}", r["verdict"],
                     r["total_positives"], w["test_season"], w["test_positives"],
                     r["min_predictors_supported"])
    log.info("power check written to %s", reports / "transfer_target_power.md")


if __name__ == "__main__":
    main()
