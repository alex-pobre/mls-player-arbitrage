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

from src.models import baselines, design, validation, zoo
from src.utils.config import Config, load_config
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
        return {"target": target, "error": "not enough seasons to form a fold"}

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
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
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


if __name__ == "__main__":
    main()
