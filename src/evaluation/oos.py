"""The out-of-sample prediction panel that every Phase 6 result is computed from.

Phase 5 answered *"is the model any good?"* and did it on the rows where the
label exists. Phase 6 asks a different question — *"would ranking players by
this have been a good idea?"* — and it cannot be answered on the same rows.

Two consequences shape this module.

**The prediction population is not the fitting population.**
A club standing at 1 February of year T+1 ranks every player it can see. It
cannot filter on an outcome that is two years away, and it cannot filter on
whether Transfermarkt will later have published a valuation. §10.3 established
that match status is informative — a 14.6pp gap between players who stay in MLS
and players who exit — so ranking only the labelled rows would select the
population on something correlated with the outcome being measured, and the
backtest would flatter itself. So models are **fitted** on labelled training
rows, exactly as in Phase 5, and **predict** on the whole eligible population of
the test season. The label is then used only to score what happened, and how
much of each portfolio is scoreable is itself reported.

**Every column here is out-of-sample by construction.**
One expanding-window fold per test season: train on seasons up to S, predict S+1.
Nothing in a row's prediction was fitted on that row's season. The panel is
therefore a record of what the system would have said at each historical
prediction date, which is the only thing a backtest can honestly be run on.

What the panel carries
----------------------

* the three Phase 5 model outputs — predicted log compensation at T+2, predicted
  log market value at T+2, and the sale classifier's **score** (used downstream
  only as a rank, per METHODOLOGY §17.3);
* ``comp_model_margin`` — the Track 1 model's prediction minus the naive fitted
  baseline's, per player. §17.2 names this as one of the two Track 1 signals;
* the two **implied-price** models and their residuals, which are the
  undervaluation signal of §17.1: what performance and characteristics say a
  player should cost, subtracted from what he does cost;
* per-row normalised conformal interval widths on the market-value prediction,
  so §17.3's "no recommendation without its interval" has something to quote;
* the observed outcomes, so the scoring is a join rather than a second pipeline.

Goalkeepers are absent, as they are from the Phase 5 outfield models: the two
feature sets are disjoint and a keeper scored on an outfield scale is a number
with no meaning. That excludes ~7.6% of the population from every Phase 6
result, and the count is reported rather than assumed away.

Usage:
    python -m src.evaluation.oos
"""

from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.evaluation import signals as signal_module
from src.models import baselines, design, diagnostics, uncertainty, validation, zoo
from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

# The three Phase 5 targets, and the short name each prediction column takes.
MODEL_TARGETS = {
    "target_log_comp_t2": "pred_log_comp_t2",
    "target_log_mv_t2": "pred_log_mv_t2",
    "target_any_fee_transfer_t2": "score_sale_t2",
}

# Prior seasons a signal column needs before it can be computed at all.
#
# NOT the same quantity as validation.MIN_TRAIN_SEASONS, which is 4, and the
# difference matters. Four is what a SCORED fold needs: a metric computed on two
# seasons of history is a metric nobody should read. Two is what a signal COLUMN
# needs to exist out-of-sample, and a signal column on an early season is used
# only as training data for the nested comparison in §17.1 — never scored, never
# reported, never in a table.
#
# Without this the first scored fold would have no earlier rows carrying a
# signal to fit the nested comparison on, and the §17.1 test would lose its
# first fold to an accounting artefact rather than to a data limitation.
SIGNAL_MIN_TRAIN_SEASONS = 2

# The two prices an undervaluation residual can be taken against, and the
# observed column each is measured from.
IMPLIED_PRICES = {
    "comp": "guaranteed_compensation",
    "mv": "market_value_eur",
}

# Descriptive columns carried through so downstream modules never have to
# re-join the model frame and risk misaligning it.
CARRY = (
    "player_id", "season", "prediction_date", "player_name", "general_position",
    "age_at_league_year_end", "minutes_played", "tm_matched",
    "guaranteed_compensation", "market_value_eur",
    "u22_slot_eligible_estimated", "seasons_observed_to_date",
    # Performance columns, carried because brief section 29 names three
    # performance-ranked baselines -- highest on-ball value, highest goals per
    # 90, and salary-adjusted performance. Without them those three select no
    # players and silently report zero, which is how a backtest ends up
    # comparing a model against nothing and calling it a win.
    "ga_total_p90", "goals_p90", "xgoals_plus_xassists_p90",
    "minutes_share_of_available",
    # Inputs to the Phase 6b composites, and to the coverage note that reports
    # who those composites cannot see.
    "is_first_observed_season",
    "ga_total_p90_delta_1y", "xgoals_plus_xassists_p90_delta_1y",
    "passes_completed_over_expected_p100_delta_1y",
    "minutes_played_delta_1y", "minutes_share_of_available_delta_1y",
)

OUTCOMES = (
    "target_log_comp_t2", "target_log_mv_t2", "target_any_fee_transfer_t2",
    "target_mv_doubled_t2", "target_comp_doubled_t2",
    "target_max_transfer_fee_eur_t2", "target_significant_transfer_t2",
)


def log1p_of(values: pd.Series | np.ndarray) -> np.ndarray:
    """``log1p`` of a money column, with negatives treated as missing.

    The same transform the targets use. It is NOT the only copy of it: four
    modules define this transform independently, and an earlier version of this
    docstring claimed otherwise. See FINAL_REVIEW §9 for the four locations and
    why they were not consolidated at the end of a finished project.
    """
    v = pd.to_numeric(pd.Series(np.asarray(values).ravel()), errors="coerce").to_numpy(float)
    return np.log1p(np.where(v < 0, np.nan, v))


def universe(frame: pd.DataFrame) -> pd.DataFrame:
    """Every player-season a club could have ranked, outfielders only."""
    rows = frame[frame["in_population"].astype(bool)
                 & ~frame["is_goalkeeper"].astype(bool)]
    return rows.reset_index(drop=True)


# --------------------------------------------------------------------------
# the implied-price model -- METHODOLOGY §17.1
# --------------------------------------------------------------------------

def implied_price_columns(cfg: Config, d: design.Design) -> tuple[list[str], list[str]]:
    """The design's columns less the groups §17.1 forbids the residual to see.

    The residual is meant to be *what a player's performance and characteristics
    say he should cost*. A monetary feature would make that circular — the model
    would predict the price from the price and the residual would be noise — and
    a field recording whether Transfermarkt tracks him is neither performance
    nor characteristic; it is a fact about a data source.

    The excluded groups are named in config rather than here, so the choice is
    visible in a settings diff rather than buried in a module.
    """
    excluded_groups = cfg.require("evaluation", "signal", "implied_price_excluded_groups")
    banned = {c for g in excluded_groups for c in diagnostics.FEATURE_GROUPS[g]}
    numeric = [c for c in d.numeric if c not in banned]
    categorical = [c for c in d.categorical if c not in banned]
    return numeric, categorical


def _fit_implied_price(price_column: str, train: pd.DataFrame, predict: pd.DataFrame,
                       numeric: list[str], categorical: list[str],
                       seed: int) -> np.ndarray | None:
    """Performance-implied log price for ``predict``, fitted on ``train`` only."""
    y = log1p_of(train[price_column])
    ok = np.isfinite(y)
    if ok.sum() < 100:
        return None
    X_tr = train.loc[ok, numeric + categorical]
    X_pr = predict[numeric + categorical]
    for c in numeric:
        X_tr[c] = pd.to_numeric(X_tr[c], errors="coerce").astype("float64")
        X_pr[c] = pd.to_numeric(X_pr[c], errors="coerce").astype("float64")
    for c in categorical:
        X_tr[c] = X_tr[c].astype("object").where(X_tr[c].notna(), None)
        X_pr[c] = X_pr[c].astype("object").where(X_pr[c].notna(), None)

    tr, pr = design.prepare_tree(X_tr.reset_index(drop=True),
                                X_pr.reset_index(drop=True), categorical)
    fitted = zoo.fit_tree(tr, pd.Series(y[ok]), pr,
                          train.loc[ok, "season"].to_numpy(), "regression", seed)
    return None if fitted is None else fitted.predictions


# --------------------------------------------------------------------------
# per-row interval widths -- METHODOLOGY §17.3
# --------------------------------------------------------------------------

def _interval_widths(d: design.Design, fold: validation.Fold,
                     predict_rows: pd.DataFrame, seed: int,
                     levels=uncertainty.NOMINAL_LEVELS) -> dict[str, np.ndarray] | None:
    """Normalised conformal half-widths for rows the fold did not fit on.

    Same discipline as Phase 5's fold-level intervals, and for the same reason:
    the model that sets the width must be the model that makes the prediction,
    so it is fitted on the training seasons *minus the most recent*, the held-out
    season calibrates, and that same fitted model scores the prediction rows.
    Re-fitting on everything after calibrating would leave a number that looks
    like an interval and guarantees nothing.

    Normalised rather than constant width because a constant interval tells a
    scout the same thing about a 19-year-old with 400 minutes as about a settled
    28-year-old. Phase 5 measured both and found both calibrated.
    """
    if len(fold.train_seasons) < 2:
        return None
    cal_season = fold.train_seasons[-1]
    proper = fold.train_seasons[:-1]
    seasons = d.seasons.to_numpy()
    proper_idx = np.flatnonzero(np.isin(seasons, proper))
    cal_idx = np.flatnonzero(seasons == cal_season)
    if min(len(proper_idx), len(cal_idx)) < 30:
        return None

    X_pred = design.prediction_matrix(d, predict_rows)
    tr, rest = design.prepare_tree(
        d.X.iloc[proper_idx],
        pd.concat([d.X.iloc[cal_idx], X_pred], ignore_index=True),
        d.categorical)
    cal_X, pred_X = rest.iloc[:len(cal_idx)], rest.iloc[len(cal_idx):]

    y_proper = d.y.iloc[proper_idx]
    fitted_cal = zoo.fit_tree(tr, y_proper, cal_X, seasons[proper_idx], "regression", seed)
    if fitted_cal is None:
        return None
    residuals = np.abs(d.y.iloc[cal_idx].to_numpy() - fitted_cal.predictions)

    in_sample = zoo.fit_tree(tr, y_proper, tr, seasons[proper_idx], "regression", seed)
    abs_res = np.abs(y_proper.to_numpy() - in_sample.predictions)
    difficulty = zoo.fit_tree(tr, pd.Series(abs_res),
                              pd.concat([cal_X, pred_X]),
                              seasons[proper_idx], "regression", seed)
    if difficulty is None:
        return None
    dm = np.clip(difficulty.predictions, 1e-6, None)
    d_cal, d_pred = dm[:len(cal_idx)], dm[len(cal_idx):]

    point = zoo.fit_tree(tr, y_proper, pred_X, seasons[proper_idx], "regression", seed)
    out = {"interval_point": point.predictions}
    for level in levels:
        tag = f"{int(level * 100)}"
        half = uncertainty.normalised_conformal_width(residuals, d_cal, d_pred, level)
        out[f"mv_interval_half_{tag}"] = half
        out[f"mv_interval_low_{tag}"] = point.predictions - half
        out[f"mv_interval_high_{tag}"] = point.predictions + half
        # As a multiplicative factor, which is what a log-scale width means to a
        # reader looking at a dollar figure.
        out[f"mv_interval_multiple_{tag}"] = np.exp(2 * half)

        # BOTH interval flavours are carried, because they answer different
        # questions and quoting only one would misrepresent the model.
        #
        # The normalised width varies per row, which is the behaviour a scout
        # wants -- a 19-year-old with 400 minutes should not get the same
        # interval as a settled 28-year-old -- and it is the only flavour that
        # can rank players by certainty. Its tail is severe: on this population
        # the 90% multiple has a median near 12 and a 99th percentile past 1,000,
        # which for those rows is an interval carrying no information at all.
        #
        # The constant width is one number per fold and cannot rank anything,
        # but it IS the figure Phase 5 validated as calibrated at a readable
        # size, and it is the honest answer to "how wide is this model's
        # interval, typically". A recommendation quotes the constant one and
        # flags the row when its normalised one is far wider.
        constant = uncertainty.split_conformal_width(residuals, level)
        out[f"mv_interval_constant_half_{tag}"] = np.full(len(point.predictions), constant)
        out[f"mv_interval_constant_multiple_{tag}"] = np.full(
            len(point.predictions), float(np.exp(2 * constant)))
    return out


# --------------------------------------------------------------------------
# the panel
# --------------------------------------------------------------------------

def build(cfg: Config, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per player-season in each scored test fold, with every prediction."""
    seed = int(cfg.require("project", "random_seed"))
    pool = universe(frame)

    designs: dict[str, design.Design] = {}
    for target in MODEL_TARGETS:
        if target not in frame.columns or frame[target].notna().sum() == 0:
            log.warning("%s absent from the frame -- skipped", target)
            continue
        designs[target] = design.build(frame, target, goalkeepers="exclude")

    if not designs:
        return pd.DataFrame(), {"error": "no target has any label in this configuration"}

    # SCORED seasons: the test folds every fitted target can score, which is the
    # same set Phase 5 reported. A panel whose columns came from different fold
    # sets would compare models across different histories without saying so.
    fold_sets = [set(f.test_season for f in validation.rolling_origin(d.seasons.tolist()))
                 for d in designs.values()]
    scored_seasons = sorted(set.intersection(*fold_sets)) if fold_sets else []
    if not scored_seasons:
        return pd.DataFrame(), {"error": "no test season is scoreable by every target"}

    # PREDICTED seasons: every season with enough prior history for a signal to
    # exist out-of-sample. The extra early seasons are training data for the
    # nested comparison of §17.1 and are never scored -- `scored_fold` marks
    # which is which, and every downstream metric filters on it.
    pool_seasons = sorted(int(s) for s in pool["season"].unique())
    predicted_seasons = sorted(
        s for i, s in enumerate(pool_seasons)
        if i >= SIGNAL_MIN_TRAIN_SEASONS and s <= max(scored_seasons))
    test_seasons = sorted(set(predicted_seasons) | set(scored_seasons))

    blocks = []
    for season in test_seasons:
        rows = pool[pool["season"] == season].reset_index(drop=True)
        block = rows[[c for c in CARRY if c in rows.columns]].copy()
        block["scored_fold"] = season in scored_seasons
        for c in OUTCOMES:
            if c in rows.columns:
                block[c] = rows[c].to_numpy()

        train_seasons = tuple(s for s in sorted(pool["season"].unique()) if s < season)
        fold = validation.Fold(train_seasons, season)
        train_pool = pool[pool["season"].isin(train_seasons)]

        # -- the three Phase 5 models -------------------------------------
        for target, column in MODEL_TARGETS.items():
            d = designs.get(target)
            if d is None:
                continue
            tr_idx = np.flatnonzero(d.seasons.isin(train_seasons).to_numpy())
            if len(tr_idx) < 100:
                # Too little history for this target in this season. The column
                # is left null rather than filled from a model fitted on 60
                # rows, and the row is training data for a nested comparison
                # that will simply not see this signal.
                continue
            X_pred = design.prediction_matrix(d, rows)
            tr, pr = design.prepare_tree(d.X.iloc[tr_idx], X_pred, d.categorical)
            fitted = zoo.fit_tree(tr, d.y.iloc[tr_idx], pr,
                                  d.seasons.to_numpy()[tr_idx], d.task, seed)
            if fitted is not None:
                block[column] = fitted.predictions

        # -- Track 1's margin over the naive bar (§17.2 signal 2) ----------
        d1 = designs.get("target_log_comp_t2")
        if d1 is not None and "pred_log_comp_t2" in block.columns:
            block["naive_log_comp_t2"] = _naive_comp_prediction(
                d1, train_seasons, rows)
            block["comp_model_margin"] = (block["pred_log_comp_t2"]
                                          - block["naive_log_comp_t2"])

        # -- the implied-price models and their residuals (§17.1) ----------
        reference = d1 if d1 is not None else next(iter(designs.values()))
        numeric, categorical = implied_price_columns(cfg, reference)
        for tag, price_column in IMPLIED_PRICES.items():
            if price_column not in pool.columns:
                continue
            implied = _fit_implied_price(price_column, train_pool, rows,
                                         numeric, categorical, seed)
            if implied is None:
                continue
            observed = log1p_of(rows[price_column])
            block[f"implied_log_{tag}"] = implied
            block[f"{tag}_residual"] = observed - implied

        # -- Phase 6b Part A: three further §31 signals (POST-HOC) ---------
        # METHODOLOGY §19. Reported alongside the pre-registered signals, never
        # in place of them. The ageing curve is fitted on `train_pool` -- the
        # training seasons only -- and the two composites need no fitting at
        # all, being cross-sectional transformations of columns already
        # knowable at the prediction date.
        for name, values in signal_module.add_signals(cfg, train_pool, rows).items():
            block[name] = values.to_numpy()

        # -- per-row intervals on the market-value prediction (§17.3) ------
        d2 = designs.get("target_log_mv_t2")
        if d2 is not None:
            widths = _interval_widths(d2, fold, rows, seed)
            if widths:
                for name, values in widths.items():
                    if name != "interval_point":
                        block[name] = values

        blocks.append(block)

    panel = pd.concat(blocks, ignore_index=True)
    panel = _derive_growth_columns(panel)
    return panel, _summarise(panel, test_seasons, designs)


def _naive_comp_prediction(d: design.Design, train_seasons: tuple[int, ...],
                           rows: pd.DataFrame) -> np.ndarray:
    """The Phase 5 bar's prediction, for rows outside the design.

    A univariate regression of the target on the compensation known at the
    prediction date, fitted on the training fold — the same *fitted* form
    Phase 5 uses, not the carried one. Phase 5 found the carried form scores
    R² = −0.40 because MLS compensation inflates; subtracting a straw man from
    the model would make ``comp_model_margin`` measure inflation.
    """
    tr_idx = np.flatnonzero(d.seasons.isin(train_seasons).to_numpy())
    x_train = log1p_of(d.frame_view["guaranteed_compensation"].iloc[tr_idx]
                       if d.frame_view is not None else
                       pd.Series(np.full(len(tr_idx), np.nan)))
    fallback = np.nanmedian(x_train)
    x_train = np.where(np.isfinite(x_train), x_train, fallback)
    model = LinearRegression().fit(x_train.reshape(-1, 1), d.y.iloc[tr_idx])

    x_pred = log1p_of(rows["guaranteed_compensation"])
    x_pred = np.where(np.isfinite(x_pred), x_pred, fallback)
    return model.predict(x_pred.reshape(-1, 1))


def _derive_growth_columns(panel: pd.DataFrame) -> pd.DataFrame:
    """Predicted and observed growth, which is what the backtest actually ranks on.

    A *level* at T+2 is mostly the level at T — that is the persistence Phase 5
    measured — so ranking on a predicted level is close to ranking on the current
    price, which is the strategy this whole phase exists to be tested against.
    Growth is the level with the price subtracted, and it is the quantity a
    recruitment decision turns on.
    """
    out = panel.copy()
    if "market_value_eur" in out.columns:
        out["log_mv_now"] = log1p_of(out["market_value_eur"])
        if "pred_log_mv_t2" in out.columns:
            out["pred_log_mv_growth"] = out["pred_log_mv_t2"] - out["log_mv_now"]
        if "target_log_mv_t2" in out.columns:
            out["obs_log_mv_growth"] = out["target_log_mv_t2"] - out["log_mv_now"]
    if "guaranteed_compensation" in out.columns:
        out["log_comp_now"] = log1p_of(out["guaranteed_compensation"])
        if "pred_log_comp_t2" in out.columns:
            out["pred_log_comp_growth"] = out["pred_log_comp_t2"] - out["log_comp_now"]
        if "target_log_comp_t2" in out.columns:
            out["obs_log_comp_growth"] = out["target_log_comp_t2"] - out["log_comp_now"]
    return out


def _summarise(panel: pd.DataFrame, test_seasons: list[int],
               designs: dict[str, design.Design]) -> dict:  # noqa: D401
    """Coverage of every derived column, because a component that is 60% present
    silently excludes 40% of the population from any score that uses it."""
    by_season = []
    for season, block in panel.groupby("season"):
        entry = {"season": int(season), "rows": int(len(block)),
                 "scored_fold": bool(block["scored_fold"].iloc[0])}
        for c in ("mv_residual", "comp_residual", "pred_log_mv_growth",
                  "score_sale_t2", "mv_interval_half_90",
                  "target_log_mv_t2", "target_any_fee_transfer_t2",
                  *signal_module.SIGNAL_COLUMNS):
            if c in block.columns:
                entry[f"coverage_{c}"] = round(float(block[c].notna().mean()), 4)
        by_season.append(entry)
    return {
        "test_seasons": [int(s) for s in test_seasons],
        "scored_seasons": sorted(int(s) for s in panel.loc[panel["scored_fold"], "season"].unique()),
        "signal_only_seasons": sorted(int(s) for s in panel.loc[~panel["scored_fold"], "season"].unique()),
        "rows": int(len(panel)),
        "scored_rows": int(panel["scored_fold"].sum()),
        "targets_fitted": sorted(designs),
        "columns": sorted(panel.columns),
        "coverage_by_season": by_season,
        # Phase 6b, POST-HOC: who the trajectory-class signals cannot see.
        "exploration_signal_coverage": signal_module.coverage_note(panel),
        "note": ("Every prediction column is out-of-sample: fitted on seasons "
                 "strictly before the row's own, predicted on the whole eligible "
                 "population rather than on the labelled subset."),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)

    frame = pd.read_parquet(cfg.path("processed") / "model_frame.parquet")
    panel, summary = build(cfg, frame)

    if panel.empty:
        log.error("no panel built: %s", summary.get("error"))
        raise SystemExit(1)

    out = cfg.path("processed") / "oos_predictions.parquet"
    panel.to_parquet(out, index=False)
    jsonio.write({"generated_at": dt.datetime.now(dt.timezone.utc)
                  .isoformat(timespec="seconds"), **summary},
                 cfg.path("processed") / "_oos_summary.json")
    log.info("wrote %s: %d rows x %d columns over seasons %s",
             out, len(panel), panel.shape[1], summary["test_seasons"])
    log.info("  %d rows in %d scored folds %s; %d rows in %s carry signals for "
             "the nested comparison only and are never scored",
             summary["scored_rows"], len(summary["scored_seasons"]),
             summary["scored_seasons"],
             summary["rows"] - summary["scored_rows"],
             summary["signal_only_seasons"])
    for row in summary["coverage_by_season"]:
        log.info("  %d%s: %d rows, mv_residual %.2f, sale score %.2f, "
                 "mv label %.2f", row["season"],
                 "" if row["scored_fold"] else " (signal only)", row["rows"],
                 row.get("coverage_mv_residual", float("nan")),
                 row.get("coverage_score_sale_t2", float("nan")),
                 row.get("coverage_target_log_mv_t2", float("nan")))


if __name__ == "__main__":
    main()
