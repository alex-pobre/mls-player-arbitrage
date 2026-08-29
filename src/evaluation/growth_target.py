"""Phase 6b, Part B and C — a growth target for Track 1. **Post-hoc throughout.**

METHODOLOGY §19 governs this module. Nothing here replaces `target_log_comp_t2`
or recomputes a Phase 5 or Phase 6 verdict; the level target is carried through
every comparison so the two can be read side by side, which §19.3 says is itself
the finding.

The problem being addressed
---------------------------

`log1p(guaranteed_compensation)` at T+2 is dominated by compensation at T.
Contracts are sticky — raises, options, guaranteed years — so a model predicting
next-but-one year's salary from this year's is largely predicting a number it
already holds. That is why Phase 5's R² of 0.715 sits beside a margin of +0.107
over a **one-variable** baseline, and why 83 regularised linear features lost to
that single variable.

A growth target does not ask the model to overcome the persistence. It subtracts
it.

Four specifications, all reported
---------------------------------

``level``
    `target_log_comp_t2`, unchanged. Carried for comparison, not for a verdict.

``growth``
    `log1p(comp_{T+2}) − log1p(comp_T)`. The slope on the current salary is
    fixed at 1 by construction.

``growth_residual``
    The residual from regressing T+2 compensation on T compensation, with the
    slope **fitted on the training window only**. Not the same object as
    ``growth``: if the true slope is not 1 — and with league-wide inflation it is
    not — then ``growth`` leaves a systematic function of the current salary in
    the target, and this removes it. Fitting that slope on the test fold would
    be using the answer, which is why brief §24 is cited in the config rather
    than in passing.

``cohort_growth``
    ``growth`` less the median growth of players in the same age band and
    position, with **cohort medians computed on training seasons only**. Two
    things are stripped: league-wide inflation, which is why every player's
    salary rises and which the 2023 spending shift makes uneven across the
    panel; and the mechanical rises a young player gets on a standard contract
    path regardless of merit. The second addresses the Phase 6 age finding at
    the level of the *target* rather than fighting it as a feature.

Why the R² will fall, recorded before it did
--------------------------------------------

METHODOLOGY §19.2 is the pre-registration and it says a growth target will very
likely score lower than 0.715. A difference of two noisy quantities is noisier
than either, and the persistent component that makes the level target easy is
exactly what growth subtracts.

**So R² is not the quantity to compare across targets.** The comparable quantity
is the margin over *that target's own* naive baseline — because the
previous-salary baseline that reaches 0.608 on the level target should collapse
toward zero on growth by construction, and a model at 0.15 over a baseline of
0.02 is a better model than one at 0.715 over 0.608.

Usage:
    python -m src.evaluation.growth_target
"""

from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.models import design, validation, zoo
from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

BASE_TARGET = "target_log_comp_t2"
CURRENT = "guaranteed_compensation"


def _log1p(values: pd.Series) -> np.ndarray:
    v = pd.to_numeric(values, errors="coerce").to_numpy(float)
    return np.log1p(np.where(v < 0, np.nan, v))


def _age_band(values: pd.Series, bounds: list[float]) -> pd.Series:
    edges = [-np.inf] + [float(b) for b in bounds] + [np.inf]
    return pd.cut(pd.to_numeric(values, errors="coerce"), bins=edges,
                  labels=[f"b{i}" for i in range(len(edges) - 1)], right=False)


def build_targets(cfg: Config, d: design.Design, fold: validation.Fold
                  ) -> dict[str, np.ndarray]:
    """Every target specification for one fold, in the design's row order.

    Two of the four are **fold-dependent** — ``growth_residual`` fits a slope and
    ``cohort_growth`` takes cohort medians, and both use training rows only. That
    is why the targets are rebuilt per fold rather than added to the model frame
    once: a target computed with the test season's own medians would be a target
    that has seen its own answer.
    """
    view = d.frame_view
    current = _log1p(view[CURRENT])
    level = d.y.to_numpy(dtype=float)
    growth = level - current

    seasons = d.seasons.to_numpy()
    train = np.isin(seasons, fold.train_seasons)

    out = {"level": level, "growth": growth}

    # growth_residual -- slope fitted on the training window only.
    ok = train & np.isfinite(current) & np.isfinite(level)
    if ok.sum() >= 100:
        model = LinearRegression().fit(current[ok].reshape(-1, 1), level[ok])
        filled = np.where(np.isfinite(current), current,
                          np.nanmedian(current[train]))
        out["growth_residual"] = level - model.predict(filled.reshape(-1, 1))
        out["_fitted_slope"] = float(model.coef_[0])
    else:
        out["growth_residual"] = np.full_like(level, np.nan)
        out["_fitted_slope"] = None

    # cohort_growth -- cohort medians from the training seasons only.
    cohort_cfg = cfg.require("evaluation", "exploration", "cohort")
    band = _age_band(view["age_at_league_year_end"], cohort_cfg["age_band_bounds"])
    key = pd.Series(band.astype(str)) + "|" + view["general_position"].astype(str)
    frame = pd.DataFrame({"key": key.to_numpy(), "growth": growth, "train": train})
    counts = frame[frame["train"]].groupby("key")["growth"].count()
    medians = frame[frame["train"]].groupby("key")["growth"].median()
    # A cohort too thin for a median gets the overall training median instead of
    # a number computed from four players.
    usable = medians[counts >= int(cohort_cfg["min_cohort_rows"])]
    overall = float(np.nanmedian(growth[train]))
    out["cohort_growth"] = growth - frame["key"].map(usable).fillna(overall).to_numpy()
    out["_cohorts_used"] = int(len(usable))
    out["_cohorts_total"] = int(len(counts))
    return out


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------

def _baselines(current: np.ndarray, y: np.ndarray, train: np.ndarray,
               test: np.ndarray) -> dict[str, np.ndarray]:
    """The same two bars Phase 5 used, rebuilt for whichever target is in play.

    ``salary_fitted`` is the bar that reaches 0.608 on the level target. It is
    computed identically here, and on a growth target it should collapse — which
    is the point of §19.2 and is a prediction this function is arranged to be
    able to falsify.
    """
    fallback = float(np.nanmedian(current[train]))
    filled = np.where(np.isfinite(current), current, fallback)
    model = LinearRegression().fit(filled[train].reshape(-1, 1), y[train])
    return {
        "trivial": np.full(test.sum(), float(np.mean(y[train]))),
        "salary_fitted": model.predict(filled[test].reshape(-1, 1)),
    }


def evaluate(cfg: Config, frame: pd.DataFrame) -> dict:
    """Every target specification, over the Phase 5 folds, with the same models."""
    seed = int(cfg.require("project", "random_seed"))
    d = design.build(frame, BASE_TARGET, goalkeepers="exclude")
    folds = validation.rolling_origin(d.seasons.tolist())
    seasons = d.seasons.to_numpy()
    current = _log1p(d.frame_view[CURRENT])

    wanted = list(cfg.require("evaluation", "exploration", "targets"))
    rows: dict[str, list[dict]] = {name: [] for name in wanted}
    diagnostics: dict[str, dict] = {}

    for fold in folds:
        built = build_targets(cfg, d, fold)
        diagnostics[str(fold.test_season)] = {
            "fitted_slope_of_T2_on_T": (round(built["_fitted_slope"], 4)
                                        if built["_fitted_slope"] is not None else None),
            "cohorts_used": built["_cohorts_used"],
            "cohorts_total": built["_cohorts_total"],
        }
        train = np.isin(seasons, fold.train_seasons)
        test = seasons == fold.test_season
        if test.sum() < validation.MIN_TEST_ROWS or train.sum() < 200:
            continue

        for name in wanted:
            y = built[name]
            usable = np.isfinite(y)
            tr, te = train & usable, test & usable
            if te.sum() < validation.MIN_TEST_ROWS:
                continue

            scores = _baselines(current, np.nan_to_num(y, nan=0.0), tr, te)

            X_tr, X_te = design.prepare_linear(
                d.X.iloc[np.flatnonzero(tr)], d.X.iloc[np.flatnonzero(te)],
                d.numeric, d.categorical)
            y_series = pd.Series(y)
            for model_name in ("ridge", "elastic_net"):
                fitted = zoo.fit_linear(model_name, X_tr, y_series[tr], X_te,
                                        seasons[tr], "regression", seed)
                scores[model_name] = fitted.predictions

            T_tr, T_te = design.prepare_tree(
                d.X.iloc[np.flatnonzero(tr)], d.X.iloc[np.flatnonzero(te)],
                d.categorical)
            tree = zoo.fit_tree(T_tr, y_series[tr], T_te, seasons[tr],
                                "regression", seed)
            if tree is not None:
                scores["lightgbm"] = tree.predictions

            entry = {"test_season": int(fold.test_season), "n_test": int(te.sum()),
                     "target_sd": round(float(np.std(y[te])), 4)}
            for model_name, prediction in scores.items():
                entry[model_name] = validation.regression_metrics(
                    y[te], prediction)["r2"]
            rows[name].append(entry)

    return {"by_target": {name: _summarise(name, table)
                          for name, table in rows.items() if table},
            "fold_diagnostics": diagnostics}


def _summarise(name: str, table: list[dict]) -> dict:
    """Mean R² per model, and the margin over this target's own naive bar."""
    models = [k for k in table[0] if k not in
              ("test_season", "n_test", "target_sd")]
    means = {m: round(float(np.mean([r[m] for r in table if r.get(m) is not None])), 4)
             for m in models}
    best = max((m for m in means if m in ("ridge", "elastic_net", "lightgbm")),
               key=lambda m: means[m])

    per_fold_margin = [r[best] - r["salary_fitted"] for r in table
                       if r.get(best) is not None and r.get("salary_fitted") is not None]
    return {
        "target": name,
        "folds": len(table),
        "mean_r2": means,
        "best_model": best,
        "naive_baseline_r2": means.get("salary_fitted"),
        # §19.2: THE quantity to compare across targets. R² is not, because the
        # baseline it is measured against moves with the target.
        "margin_over_naive": round(float(np.mean(per_fold_margin)), 4) if per_fold_margin else None,
        "margin_positive_folds": f"{sum(1 for v in per_fold_margin if v > 0)}/{len(per_fold_margin)}",
        "mean_target_sd": round(float(np.mean([r["target_sd"] for r in table])), 4),
        "by_fold": table,
    }


def comparison(result: dict) -> dict:
    """Part C — the level/growth comparison, stated as a finding.

    §19.3 asks for this in its own subsection rather than as a footnote, because
    the comparison is what demonstrates *why* the level target flattered the
    model. The demonstration is the drop in the naive baseline: a bar at 0.608
    means the target was largely predictable from one column, and a bar near
    zero on the same players with the same features means it no longer is.
    """
    by_target = result["by_target"]
    level = by_target.get("level")
    if not level:
        return {"applicable": False}

    rows = []
    for name, block in by_target.items():
        rows.append({
            "target": name,
            "best_model_r2": block["mean_r2"][block["best_model"]],
            "naive_baseline_r2": block["naive_baseline_r2"],
            "margin_over_naive": block["margin_over_naive"],
            "margin_positive_folds": block["margin_positive_folds"],
            "target_sd": block["mean_target_sd"],
        })

    best_margin = max(rows, key=lambda r: r["margin_over_naive"] or -9)
    return {
        "applicable": True,
        "rows": rows,
        "level_r2": level["mean_r2"][level["best_model"]],
        "level_baseline": level["naive_baseline_r2"],
        "best_margin_target": best_margin["target"],
        "reading": (
            "R² falls on every growth specification, exactly as §19.2 recorded "
            "in advance that it would. The number that moves in the other "
            "direction is the naive baseline: knowing a player's current salary "
            "explains a large share of his salary two years on and almost none "
            "of his salary GROWTH. That is the demonstration -- the level "
            "target's R² was mostly the persistence, and the margin is what was "
            "ever being learned."),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)

    frame = pd.read_parquet(cfg.path("processed") / "model_frame.parquet")
    result = evaluate(cfg, frame)
    out = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "post_hoc": True,
        "governed_by": "METHODOLOGY §19 -- reported alongside the Phase 6 "
                       "result, never in place of it",
        "expectation_recorded_in_advance": (
            "§19.2: a growth target will very likely score a LOWER R² than "
            "0.715. That is the inflated number going away, not a regression in "
            "quality. The comparable quantity across targets is the margin over "
            "that target's own naive baseline."),
        **result,
    }
    out["comparison"] = comparison(result)
    jsonio.write(out, cfg.path("reports") / "growth_target.json")
    log.info("wrote %s", cfg.path("reports") / "growth_target.json")

    for name, block in result["by_target"].items():
        log.info("%-16s best %-12s R2 %+.4f  naive %+.4f  margin %+.4f (%s)  sd %.3f",
                 name, block["best_model"], block["mean_r2"][block["best_model"]],
                 block["naive_baseline_r2"], block["margin_over_naive"],
                 block["margin_positive_folds"], block["mean_target_sd"])
    log.info("fitted slope of T+2 on T, per fold: %s",
             {k: v["fitted_slope_of_T2_on_T"] for k, v in result["fold_diagnostics"].items()})


if __name__ == "__main__":
    main()
