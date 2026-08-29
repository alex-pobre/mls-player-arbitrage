"""Fit every model on every fold, and answer the Phase 5 gate question.

The gate asks two things: *does it beat the naive baseline out-of-sample, and
are the intervals calibrated?* This module answers the first and hands the
second to :mod:`src.models.uncertainty`.

What runs, in order
-------------------

1. **Baselines first**, before any model exists to flatter. METHODOLOGY §15.1
   makes beating `previous_value` a gate condition on Track 1, so the bar is
   established rather than discovered.
2. **Ridge, elastic net, LightGBM** — per fold, hyperparameters chosen on an
   inner split of the training seasons only.
3. **Per-fold metrics with label coverage in the same row**, which METHODOLOGY
   §15.2 requires and which this module has no option to switch off.
4. **The two confound tests** from §15.2: does the fold trend survive holding
   coverage constant, and is the labelled population's composition stable.

Nothing here pools folds into a single headline without also reporting the
spread. With nine folds, a mean is a summary of nine numbers and the nine
numbers are the finding.

Usage:
    python -m src.models.train
    python -m src.models.train --target target_log_comp_t2
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

from src.models import baselines, design, uncertainty, validation, zoo
from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

# The three targets Phase 5 fits. Track 1 first, because it is the control for
# the coverage confound and the one with the pre-registered gate condition.
DEFAULT_TARGETS = (
    "target_log_comp_t2",
    "target_log_mv_t2",
    "target_any_fee_transfer_t2",
)

# Covariates for the composition check. Chosen because §10.3 showed match status
# is informative, so these are the axes on which a labelled set could differ from
# the population it is drawn from.
COMPOSITION_COVARIATES = (
    "minutes_played",
    "age_at_league_year_end",
    "guaranteed_compensation",
    "ga_total_p90",
    "minutes_share_of_available",
)


def _fit_one_fold(frame: pd.DataFrame, d: design.Design, fold: validation.Fold,
                  seed: int) -> dict[str, np.ndarray]:
    """Every model's predictions on one test fold, keyed by model name."""
    train_mask = d.seasons.isin(fold.train_seasons).to_numpy()
    test_mask = (d.seasons == fold.test_season).to_numpy()
    train_idx = np.flatnonzero(train_mask)
    test_idx = np.flatnonzero(test_mask)
    if len(test_idx) == 0 or len(train_idx) == 0:
        return {}

    # Baselines read from the model frame rather than the design matrix, because
    # `previous_value` needs a monetary column the design may have excluded.
    preds = baselines.all_baselines(
        d.frame_view, d.X, d.y, d.task, d.target, train_idx, test_idx, seed)

    seasons_train = d.seasons.to_numpy()[train_idx]

    lin_tr, lin_te = design.prepare_linear(
        d.X.iloc[train_idx], d.X.iloc[test_idx], d.numeric, d.categorical)
    # One linear family for classification -- penalised logistic regression is
    # the only one on offer -- and two for regression.
    linear_names = (("logistic",) if d.task == "classification"
                    else ("ridge", "elastic_net"))
    for name in linear_names:
        fitted = zoo.fit_linear(name, lin_tr, d.y.iloc[train_idx], lin_te,
                                seasons_train, d.task, seed)
        preds[fitted.name] = fitted.predictions

    tree_tr, tree_te = design.prepare_tree(
        d.X.iloc[train_idx], d.X.iloc[test_idx], d.categorical)
    fitted = zoo.fit_tree(tree_tr, d.y.iloc[train_idx], tree_te,
                          seasons_train, d.task, seed)
    if fitted is not None:
        preds[fitted.name] = fitted.predictions
    return preds


def _conformal_fold(d: design.Design, fold: validation.Fold, seed: int) -> dict | None:
    """Split-conformal intervals for one fold, with a proper calibration split.

    The discipline that makes this conformal rather than decorative: the model
    whose residuals set the width must be the same model that predicts the test
    fold. So it is fitted on the training seasons MINUS the most recent one, the
    held-out season becomes the calibration set, and that same fitted model
    predicts the test season. Re-fitting on everything after calibrating would
    quietly invalidate the width.

    The difficulty estimate for the normalised interval is a second model fitted
    on the PROPER-TRAINING residuals only, never on the calibration set — using
    the calibration set for both the scale and the quantile is the usual way
    normalised conformal loses its guarantee.
    """
    train_seasons = fold.train_seasons
    if len(train_seasons) < 2:
        return None
    cal_season = train_seasons[-1]
    proper = train_seasons[:-1]

    seasons = d.seasons.to_numpy()
    proper_idx = np.flatnonzero(np.isin(seasons, proper))
    cal_idx = np.flatnonzero(seasons == cal_season)
    test_idx = np.flatnonzero(seasons == fold.test_season)
    if min(len(proper_idx), len(cal_idx), len(test_idx)) < 30:
        return None

    tr, rest = design.prepare_tree(
        d.X.iloc[proper_idx],
        pd.concat([d.X.iloc[cal_idx], d.X.iloc[test_idx]]),
        d.categorical)
    cal_X, test_X = rest.iloc[:len(cal_idx)], rest.iloc[len(cal_idx):]

    fitted = zoo.fit_tree(tr, d.y.iloc[proper_idx], cal_X,
                          seasons[proper_idx], d.task, seed)
    if fitted is None:
        return None
    pred_cal = fitted.predictions
    fitted_test = zoo.fit_tree(tr, d.y.iloc[proper_idx], test_X,
                               seasons[proper_idx], d.task, seed)
    pred_test = fitted_test.predictions

    if d.task != "regression":
        return {"pred_test": pred_test, "y_test": d.y.iloc[test_idx].to_numpy()}

    # Difficulty model: absolute residual on the proper-training rows, fitted
    # with the same family. Its own in-sample optimism makes intervals slightly
    # narrow, which is precisely what the empirical coverage check will catch.
    train_pred = zoo.fit_tree(tr, d.y.iloc[proper_idx], tr,
                              seasons[proper_idx], d.task, seed).predictions
    abs_res = np.abs(d.y.iloc[proper_idx].to_numpy() - train_pred)
    diff_model = zoo.fit_tree(tr, pd.Series(abs_res),
                              pd.concat([cal_X, test_X]),
                              seasons[proper_idx], "regression", seed)
    if diff_model is None:
        difficulty_cal = difficulty_test = None
    else:
        dm = np.clip(diff_model.predictions, 1e-6, None)
        difficulty_cal, difficulty_test = dm[:len(cal_idx)], dm[len(cal_idx):]

    return {
        "intervals": uncertainty.conformal_for_fold(
            d.y.iloc[cal_idx].to_numpy(), pred_cal,
            d.y.iloc[test_idx].to_numpy(), pred_test,
            difficulty_cal, difficulty_test),
        "pred_test": pred_test,
        "y_test": d.y.iloc[test_idx].to_numpy(),
    }


def _recalibrated_predictions(d: design.Design, folds: list[validation.Fold],
                              seed: int) -> dict[int, np.ndarray]:
    """Per fold: isotonic-recalibrated test probabilities.

    Uses the same proper-train / calibration-season split as the conformal
    intervals, for the same reason — the mapping must be fitted on data the
    model that produced the scores has not seen.
    """
    out: dict[int, np.ndarray] = {}
    seasons = d.seasons.to_numpy()
    for fold in folds:
        if len(fold.train_seasons) < 2:
            continue
        cal_season = fold.train_seasons[-1]
        proper = fold.train_seasons[:-1]
        proper_idx = np.flatnonzero(np.isin(seasons, proper))
        cal_idx = np.flatnonzero(seasons == cal_season)
        test_idx = np.flatnonzero(seasons == fold.test_season)
        if min(len(proper_idx), len(cal_idx), len(test_idx)) < 50:
            continue

        tr, rest = design.prepare_tree(
            d.X.iloc[proper_idx],
            pd.concat([d.X.iloc[cal_idx], d.X.iloc[test_idx]]),
            d.categorical)
        fitted = zoo.fit_tree(tr, d.y.iloc[proper_idx], rest,
                              seasons[proper_idx], d.task, seed)
        if fitted is None:
            continue
        prob_cal = fitted.predictions[:len(cal_idx)]
        prob_test = fitted.predictions[len(cal_idx):]
        mapped = uncertainty.isotonic_recalibrate(
            prob_cal, d.y.iloc[cal_idx].to_numpy(), prob_test)
        if mapped is not None:
            out[fold.test_season] = mapped
    return out


def run_uncertainty(d: design.Design, folds: list[validation.Fold], seed: int,
                    y_true: dict[int, np.ndarray] | None = None,
                    y_pred: dict[int, np.ndarray] | None = None) -> dict:
    """Interval calibration for a regression target, or probability calibration
    for a classification one. The second half of the Phase 5 gate question.

    For classification the predictions are the ones the AUC was computed on,
    passed in rather than re-derived: a calibration verdict about a differently
    fitted model would be a verdict about a model nobody is reporting.

    For regression the intervals need their own fit, because split conformal
    requires the width to come from a model that has not seen the calibration
    season. That model is one season shorter than the headline one, and its
    point predictions are correspondingly slightly worse — which makes the
    coverage check conservative rather than optimistic.
    """
    out: dict = {}

    if d.task != "regression":
        if not y_true or not y_pred:
            return {"usable": False, "reason": "no predictions supplied"}
        seasons = sorted(set(y_true) & set(y_pred))
        keys = ("n", "usable", "base_rate", "brier",
                "brier_skill_vs_base_rate", "max_absolute_gap")

        raw_pooled = uncertainty.probability_calibration(
            np.concatenate([y_true[s] for s in seasons]),
            np.concatenate([y_pred[s] for s in seasons]))
        raw_by_fold = {int(s): uncertainty.probability_calibration(
            y_true[s], y_pred[s]) for s in seasons}

        # Recalibrated, on a held-out training season per fold.
        recal = _recalibrated_predictions(d, folds, seed)
        out = {
            "usable": True,
            "folds_evaluated": len(seasons),
            "calibration": raw_pooled,
            "calibration_by_fold": {
                s: {k: v[k] for k in keys if k in v} for s, v in raw_by_fold.items()},
            "note": ("Pooled across folds whose base rates differ, so the pooled "
                     "figure mixes populations; the per-fold rows are the ones "
                     "to read."),
        }
        if recal:
            r_seasons = sorted(recal)
            out["recalibrated"] = uncertainty.probability_calibration(
                np.concatenate([y_true[s] for s in r_seasons]),
                np.concatenate([recal[s] for s in r_seasons]))
            out["recalibrated_by_fold"] = {
                int(s): {k: v[k] for k in keys if k in v}
                for s, v in ((s, uncertainty.probability_calibration(
                    y_true[s], recal[s])) for s in r_seasons)}
            out["recalibration"] = (
                "Isotonic, fitted on a held-out training season per fold and "
                "applied to the test fold. Monotone, so the ranking and hence "
                "the AUC are unchanged by construction; only the numbers "
                "attached to the order move.")
        return out

    by_fold: dict[int, dict] = {}
    for fold in folds:
        got = _conformal_fold(d, fold, seed)
        if got is not None and "intervals" in got:
            by_fold[fold.test_season] = got["intervals"]

    if not by_fold:
        return {"usable": False, "folds_evaluated": 0,
                "reason": "no fold had enough rows for a calibration split"}
    out["folds_evaluated"] = len(by_fold)
    out["by_fold"] = {int(s): v for s, v in by_fold.items()}
    out["summary"] = uncertainty.summarise_coverage(by_fold)
    out["usable"] = True
    return out


def run_target(cfg: Config, frame: pd.DataFrame, target: str,
               goalkeepers: str = "exclude") -> dict:
    """Rolling-origin evaluation of every model and baseline for one target."""
    seed = int(cfg.require("project", "random_seed"))
    d = design.build(frame, target, goalkeepers=goalkeepers)
    # The baselines need columns the design deliberately dropped, so they get a
    # view of the source rows in the same order as the design matrix.
    d.frame_view = _aligned_view(frame, d, target, goalkeepers)

    folds = validation.rolling_origin(d.seasons.tolist())
    if not folds:
        # Distinguish "this target does not exist in this configuration" from
        # "there is not enough history". Under the ASA-only tier every Track 2
        # target is empty by design, and reporting that as a fold shortage would
        # describe a data problem that is not there.
        reason = ("the Transfermarkt overlay is disabled, so this target has no "
                  "observations -- expected under the ASA-only tier"
                  if len(d) == 0 and not cfg.overlay_enabled else
                  f"only {d.seasons.nunique()} seasons carry a label; "
                  f"{validation.MIN_TRAIN_SEASONS + 1} are needed to score a fold")
        log.warning("%s not evaluated: %s", target, reason)
        return {"target": target, "error": reason, "design": d.summary()}

    coverage = validation.label_coverage_by_season(frame, target, d.horizon)

    y_true: dict[int, np.ndarray] = {}
    per_model: dict[str, dict[int, np.ndarray]] = {}
    rank: dict[int, np.ndarray] = {}

    for fold in folds:
        test_idx = np.flatnonzero((d.seasons == fold.test_season).to_numpy())
        y_true[fold.test_season] = d.y.iloc[test_idx].to_numpy()
        rank[fold.test_season] = pd.to_numeric(
            d.frame_view["minutes_played"].iloc[test_idx], errors="coerce"
        ).fillna(0).to_numpy()

        preds = _fit_one_fold(frame, d, fold, seed)
        for name, values in preds.items():
            per_model.setdefault(name, {})[fold.test_season] = np.asarray(values)
        log.info("  %-28s fold %s: %d train / %d test rows",
                 target, fold.name,
                 int((d.seasons.isin(fold.train_seasons)).sum()), len(test_idx))

    tables = {}
    for name, preds in per_model.items():
        filled = {f.test_season: preds.get(f.test_season, np.array([]))
                  for f in folds}
        truths = {f.test_season: (y_true[f.test_season]
                                  if len(filled[f.test_season]) else np.array([]))
                  for f in folds}
        tables[name] = validation.fold_metrics(
            d.task, folds, truths, filled, coverage)

    primary = baselines.primary_baseline(target)
    result = {
        "target": target,
        "goalkeepers": goalkeepers,
        "design": d.summary(),
        "excluded_from_design": d.excluded,
        "folds": [f.name for f in folds],
        "primary_baseline": primary,
        "by_model": {n: t.to_dict("records") for n, t in tables.items()},
        "summary": _summarise(d.task, tables, primary),
        "repeated_players": validation.repeated_player_share(
            d.player_ids, folds, d.seasons),
    }

    best = result["summary"]["best_model"]
    if best and best in per_model:
        result["coverage_confound"] = validation.coverage_matched_comparison(
            d.task, folds, y_true, per_model[best], coverage, rank, seed)
    result["composition"] = validation.composition_shift(
        frame, target, d.horizon, list(COMPOSITION_COVARIATES))
    best_preds = per_model.get(result["summary"]["best_model"] or "", {})
    result["uncertainty"] = run_uncertainty(d, folds, seed, y_true, best_preds)
    return result


def _aligned_view(frame: pd.DataFrame, d: design.Design, target: str,
                  goalkeepers: str) -> pd.DataFrame:
    """The source rows behind the design matrix, in the same order."""
    horizon = d.horizon
    rows = frame[frame["in_population"]
                 & frame[f"horizon_reached_t{horizon}"].astype(bool)
                 & frame[target].notna()].copy()
    is_gk = rows["is_goalkeeper"].astype(bool)
    if goalkeepers == "exclude":
        rows = rows[~is_gk]
    elif goalkeepers == "only":
        rows = rows[is_gk]
    return rows.reset_index(drop=True)


def _summarise(task: str, tables: dict[str, pd.DataFrame], primary: str) -> dict:
    """Fold-level spread, not just a mean, and the verdict against the baseline."""
    key = "r2" if task == "regression" else "auc"
    rows = {}
    for name, table in tables.items():
        usable = table[table["reliable"] & table[key].notna()]
        if usable.empty:
            continue
        values = usable[key].astype(float)
        rows[name] = {
            "folds_scored": int(len(values)),
            f"{key}_mean": round(float(values.mean()), 4),
            f"{key}_median": round(float(values.median()), 4),
            f"{key}_min": round(float(values.min()), 4),
            f"{key}_max": round(float(values.max()), 4),
            f"{key}_sd": round(float(values.std(ddof=1)), 4) if len(values) > 1 else None,
            "per_fold": {int(s): round(float(v), 4)
                         for s, v in zip(usable["test_season"], values)},
        }

    baseline_row = rows.get(primary)
    verdict = {}
    if baseline_row is not None:
        base = baseline_row["per_fold"]
        for name, row in rows.items():
            if name == primary:
                continue
            deltas = {s: round(row["per_fold"][s] - base[s], 4)
                      for s in row["per_fold"] if s in base}
            if not deltas:
                continue
            wins = sum(1 for v in deltas.values() if v > 0)
            verdict[name] = {
                "beats_baseline_in_folds": f"{wins}/{len(deltas)}",
                "mean_delta": round(float(np.mean(list(deltas.values()))), 4),
                "min_delta": round(float(min(deltas.values())), 4),
                "per_fold_delta": deltas,
                # The gate condition: beaten, not merely close.
                "beats_baseline_in_every_fold": wins == len(deltas),
            }

    models_only = {n: r for n, r in rows.items() if not baselines.is_baseline(n)}
    best = max(models_only, key=lambda n: models_only[n][f"{key}_mean"]) \
        if models_only else None
    return {"metric": key, "by_model": rows, "vs_primary_baseline": verdict,
            "best_model": best}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--target", action="append", default=None)
    ap.add_argument("--goalkeepers", default="exclude",
                    choices=("exclude", "only", "all"))
    a = ap.parse_args()
    cfg = load_config(a.config)

    frame = pd.read_parquet(cfg.path("processed") / "model_frame.parquet")
    targets = a.target or list(DEFAULT_TARGETS)

    results = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "random_seed": int(cfg.require("project", "random_seed")),
        "goalkeepers": a.goalkeepers,
        "by_target": {},
    }
    for target in targets:
        log.info("=== %s ===", target)
        results["by_target"][target] = run_target(cfg, frame, target, a.goalkeepers)

    out = cfg.path("reports") / "model_results.json"
    out.write_text(jsonio.dumps(results), encoding="utf-8")
    log.info("wrote %s", out)

    for target, res in results["by_target"].items():
        if "summary" not in res:
            continue
        key = res["summary"]["metric"]
        log.info("--- %s (%s) ---", target, key)
        for name, row in sorted(res["summary"]["by_model"].items(),
                                key=lambda kv: -kv[1][f"{key}_mean"]):
            log.info("    %-22s %s mean %+.4f  [%+.4f, %+.4f]  sd %s",
                     name, key, row[f"{key}_mean"], row[f"{key}_min"],
                     row[f"{key}_max"], row[f"{key}_sd"])
        for name, v in res["summary"]["vs_primary_baseline"].items():
            log.info("    vs %-19s %s beats in %s folds, mean delta %+.4f",
                     res["primary_baseline"], name,
                     v["beats_baseline_in_folds"], v["mean_delta"])
        unc = res.get("uncertainty", {})
        for key, row in unc.get("summary", {}).items():
            log.info("    interval %-24s nominal %.0f%% -> empirical %.1f%% "
                     "(%s folds on target) %s",
                     key, 100 * row["nominal"],
                     100 * row["pooled_empirical_coverage"],
                     row["folds_on_target"],
                     "CALIBRATED" if row["calibrated"] else "NOT CALIBRATED")
        cal = unc.get("calibration")
        if cal and cal.get("usable"):
            log.info("    probability calibration POOLED: Brier %.4f "
                     "(skill %+.3f vs base rate), max gap %.3f", cal["brier"],
                     cal["brier_skill_vs_base_rate"], cal["max_absolute_gap"])
            for s, row in unc.get("calibration_by_fold", {}).items():
                if not row.get("usable"):
                    continue
                log.info("      raw   fold %s base rate %.3f  Brier %.4f  "
                         "skill %+.3f  max gap %.3f", s, row["base_rate"],
                         row["brier"], row["brier_skill_vs_base_rate"],
                         row["max_absolute_gap"])
        rec = unc.get("recalibrated")
        if rec and rec.get("usable"):
            log.info("    after isotonic recalibration: Brier %.4f "
                     "(skill %+.3f), max gap %.3f", rec["brier"],
                     rec["brier_skill_vs_base_rate"], rec["max_absolute_gap"])
            for s, row in unc.get("recalibrated_by_fold", {}).items():
                if not row.get("usable"):
                    continue
                log.info("      recal fold %s base rate %.3f  Brier %.4f  "
                         "skill %+.3f  max gap %.3f", s, row["base_rate"],
                         row["brier"], row["brier_skill_vs_base_rate"],
                         row["max_absolute_gap"])


if __name__ == "__main__":
    main()
