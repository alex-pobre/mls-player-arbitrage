"""The undervaluation signal, and the pre-registered test of whether it exists.

This module answers the Phase 6 gate question — *"does the signal add
information beyond 'pick cheap players'?"* — and it is written to be capable of
answering **no**. METHODOLOGY §17.1 and §17.2 fixed the signals, the outcomes and
the verdict thresholds before any of this code existed, and §17.2 fixed the
consequence of a null result: if neither Track 1 signal carries out-of-sample
information beyond the price, Track 1 is reported as a control rather than a
product.

The test is nested, and that is the whole design
------------------------------------------------

A residual is ``price − f(performance)``. Scored on its own it would look
impressive, because it contains the price and the price predicts everything. So
the comparison is against a model that **already knows the price**: the
increment measures whether ``f(performance)`` adds anything the price does not
already carry, which is exactly what "beyond pick cheap players" means.

The nesting also disposes of a confound that would otherwise sink the test.
Market-value growth is ``MV(T+2) − MV(T)``; the residual contains ``MV(T)``; any
noise in ``MV(T)`` therefore produces mechanical mean reversion between them,
and a standalone test would read that as signal. The mechanism runs entirely
through the price level, which the nested baseline holds fixed.

Direction is reported separately from magnitude
-----------------------------------------------

An increment in R² or AUC is direction-agnostic: a signal that predicts the
outcome *backwards* still adds explanatory power. So the fitted standardised
coefficient on the signal travels with every increment. A negative residual is
the undervaluation direction — paid less than the performance implies — so the
theory predicts a **negative** coefficient on the residual for a growth outcome.
A positive one would mean the increment is real and the *interpretation* is
wrong, and that is a distinction this project will not let a table hide.

Two model families, one verdict
-------------------------------

The primary estimator is regularised linear, because the quantity of interest is
a small increment and a low-variance estimator measures a small quantity better.
A gradient-boosted variant is fitted alongside so the verdict does not rest on a
family choice; where the two disagree, the disagreement is the result.

Usage:
    python -m src.evaluation.undervaluation
"""

from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from src.evaluation import oos
from src.models import validation, zoo
from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

# The prices the nested baseline knows. This is the "pick cheap players"
# opponent, and it is deliberately the strong form: BOTH observed prices, plus an
# indicator for the market value being absent, because §10.3 established that
# absence is itself informative and hiding it would weaken the opponent.
PRICE_COLUMNS = ("log_comp_now", "log_mv_now")

# A SECOND baseline, added after the first results and labelled as a diagnostic
# rather than as the pre-registered test.
#
# The compensation residual cleared §17.1 on market-value growth and did it with
# the coefficient POSITIVE in every fold -- players paid MORE than their
# performance implies appreciate more, which is the reverse of the undervaluation
# story the residual was built to express. The obvious mechanism is age: MLS pays
# veterans more, so a young player's performance-implied compensation is low, his
# residual is therefore high, and young players appreciate. On that reading the
# residual is an age proxy wearing an economic name.
#
# So the same comparison is run against a baseline that already knows the
# player's age. If the increment survives, the residual carries something age
# does not; if it collapses, the "signal" was age and saying so is the finding.
# The section 17.1 verdicts remain the ones computed against PRICE_COLUMNS -- a
# criterion is not re-specified because a result was surprising -- and this runs
# beside them.
PRICE_AND_AGE_COLUMNS = ("log_comp_now", "log_mv_now", "age_at_league_year_end")

BASELINES = {"price": PRICE_COLUMNS, "price_and_age": PRICE_AND_AGE_COLUMNS}

# Signal -> (which track it belongs to, whether §17.1/§17.2 pre-registered it).
SIGNALS: dict[str, dict] = {
    "comp_residual": {
        "phase": "6",
        "track": 1, "pre_registered": True,
        "description": "observed log compensation minus the compensation "
                       "implied by performance and characteristics",
        "undervalued_direction": "negative",
    },
    "mv_residual": {
        "phase": "6",
        "track": 2, "pre_registered": True,
        "description": "observed log market value minus the market value "
                       "implied by performance and characteristics",
        "undervalued_direction": "negative",
    },
    "comp_model_margin": {
        "phase": "6",
        "track": 1, "pre_registered": True,
        "description": "Track 1's predicted log compensation at T+2 minus the "
                       "naive fitted baseline's prediction for the same player",
        "undervalued_direction": "positive",
    },
    # -- Phase 6b Part A. POST-HOC, METHODOLOGY §19. Reported alongside the
    # -- pre-registered signals; none of these can satisfy §17.1 or §17.2, and
    # -- `pre_registered: False` is what enforces that in `track_1_verdict`.
    "trajectory_signal": {
        "track": None, "pre_registered": False, "phase": "6b",
        "description": "direction of change in production across consecutive "
                       "seasons -- improvement rather than quality",
        "undervalued_direction": "positive",
    },
    "playing_time_growth": {
        "track": None, "pre_registered": False, "phase": "6b",
        "description": "change in minutes and in share of available minutes -- "
                       "a club's revealed opinion, expressed before the market "
                       "reprices",
        "undervalued_direction": "positive",
    },
    "age_curve_deviation": {
        "track": None, "pre_registered": False, "phase": "6b",
        "description": "production above the position's ageing curve at that "
                       "age (brief §14), the curve fitted on training seasons "
                       "only",
        "undervalued_direction": "positive",
    },
    "pred_log_mv_growth": {
        "phase": "6",
        "track": 2, "pre_registered": False,
        "description": "Track 2's predicted log market-value growth to T+2. NOT "
                       "pre-registered: reported because the Opportunity Score "
                       "ranks on it, and its verdict is not used to satisfy "
                       "§17.1 or §17.2.",
        "undervalued_direction": "positive",
    },
}

# Outcome -> (column, task, whether the population is restricted).
OUTCOMES: dict[str, dict] = {
    "mv_growth_t2": {"column": "obs_log_mv_growth", "task": "regression",
                     "label": "Market-value growth to T+2"},
    "comp_growth_t2": {"column": "obs_log_comp_growth", "task": "regression",
                       "label": "Compensation growth to T+2"},
    "fee_bearing_sale_t2": {"column": "target_any_fee_transfer_t2",
                            "task": "classification",
                            "label": "Any fee-bearing sale by T+2"},
    "breakout_t2": {"column": "target_mv_doubled_t2", "task": "classification",
                    "label": "Breakout — market value doubled by T+2"},
    "transfer_fee_given_sale_t2": {"column": "_log_transfer_fee", "task": "regression",
                                   "label": "Transfer fee, given a sale",
                                   "restrict": "sold"},
}

# Minimum test rows before a fold contributes a verdict. Below this the fold is
# reported with its n and excluded from the count, rather than averaged in.
MIN_FOLD_ROWS = 50
MIN_FOLD_POSITIVES = 10


# --------------------------------------------------------------------------
# assembling one comparison
# --------------------------------------------------------------------------

def prepare_outcome(panel: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """The panel with the outcome column materialised and the population set."""
    spec = OUTCOMES[outcome]
    out = panel.copy()
    if spec["column"] == "_log_transfer_fee":
        sold = out["target_any_fee_transfer_t2"].astype("boolean").fillna(False)
        fee = pd.to_numeric(out["target_max_transfer_fee_eur_t2"], errors="coerce")
        out["_log_transfer_fee"] = np.where(sold & (fee > 0), np.log1p(fee), np.nan)
    return out


def _matrix(rows: pd.DataFrame, signal: str | None,
            medians: pd.Series | None,
            base: tuple[str, ...] = PRICE_COLUMNS) -> tuple[pd.DataFrame, pd.Series]:
    """Price columns, their missingness indicators, and optionally the signal.

    The indicator is not decoration. A market value is absent for 19–41% of the
    population depending on the season, and §10.3 established that absence
    correlates with the outcome. Imputing a median and saying nothing would throw
    away the more informative half.
    """
    cols = list(base) + ([signal] if signal else [])
    X = rows[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    for c in cols:
        X[f"{c}__missing"] = X[c].isna().astype(float)
    fill = medians if medians is not None else X[cols].median()
    X[cols] = X[cols].fillna(fill).fillna(0.0)
    return X, (fill if medians is None else medians)


def _fit_score(task: str, X_tr: pd.DataFrame, y_tr: pd.Series,
               X_te: pd.DataFrame, y_te: pd.Series, family: str,
               seasons_tr: np.ndarray, seed: int) -> tuple[float | None, dict]:
    """One model, one fold. Returns the metric and the fitted signal coefficient."""
    if family == "linear":
        scaler = StandardScaler().fit(X_tr)
        tr = pd.DataFrame(scaler.transform(X_tr), columns=X_tr.columns)
        te = pd.DataFrame(scaler.transform(X_te), columns=X_te.columns)
        if task == "regression":
            model = Ridge(alpha=1.0, random_state=seed).fit(tr, y_tr)
            pred = model.predict(te)
            coefs = dict(zip(tr.columns, model.coef_))
        else:
            if y_tr.nunique() < 2:
                return None, {}
            model = LogisticRegression(max_iter=3000, random_state=seed).fit(tr, y_tr)
            pred = model.predict_proba(te)[:, 1]
            coefs = dict(zip(tr.columns, model.coef_.ravel()))
    else:
        fitted = zoo.fit_tree(X_tr, y_tr, X_te, seasons_tr, task, seed)
        if fitted is None:
            return None, {}
        pred, coefs = fitted.predictions, {}

    metrics = validation.score(task, y_te.to_numpy(), pred)
    key = "r2" if task == "regression" else "auc"
    return metrics.get(key), coefs


def compare(panel: pd.DataFrame, signal: str, outcome: str, seed: int,
            family: str = "linear", baseline: str = "price") -> dict:
    """The nested comparison for one signal against one outcome, per fold."""
    base = BASELINES[baseline]
    spec = OUTCOMES[outcome]
    task, column = spec["task"], spec["column"]
    frame = prepare_outcome(panel, outcome)

    usable = frame[frame[column].notna() & frame[signal].notna()].copy()
    y_all = pd.to_numeric(usable[column], errors="coerce")
    if task == "classification":
        y_all = y_all.astype(float)

    rows = []
    for season in sorted(usable.loc[usable["scored_fold"], "season"].unique()):
        train = usable[usable["season"] < season]
        test = usable[(usable["season"] == season) & usable["scored_fold"]]
        if len(train) < 200 or len(test) < MIN_FOLD_ROWS:
            rows.append({"test_season": int(season), "n_test": int(len(test)),
                         "n_train": int(len(train)), "scored": False,
                         "reason": "too few rows to fit or to score"})
            continue
        y_tr = y_all.loc[train.index]
        y_te = y_all.loc[test.index]
        if task == "classification":
            if y_te.nunique() < 2 or y_te.sum() < MIN_FOLD_POSITIVES:
                rows.append({"test_season": int(season), "n_test": int(len(test)),
                             "positives": int(y_te.sum()), "scored": False,
                             "reason": f"fewer than {MIN_FOLD_POSITIVES} positives "
                                       f"in the test fold"})
                continue

        X_tr_price, medians = _matrix(train, None, None, base)
        X_te_price, _ = _matrix(test, None, medians, base)
        X_tr_full, medians_full = _matrix(train, signal, None, base)
        X_te_full, _ = _matrix(test, signal, medians_full, base)
        seasons_tr = train["season"].to_numpy()

        price_only, _ = _fit_score(task, X_tr_price, y_tr, X_te_price, y_te,
                                   family, seasons_tr, seed)
        full, coefs = _fit_score(task, X_tr_full, y_tr, X_te_full, y_te,
                                 family, seasons_tr, seed)
        # The signal alone, so a reader sees the level and not only the
        # increment. A signal that scores 0.6 alone and adds 0.001 over the
        # price is duplicating the price, and both numbers are needed to see it.
        X_tr_solo = X_tr_full[[signal, f"{signal}__missing"]]
        X_te_solo = X_te_full[[signal, f"{signal}__missing"]]
        solo, _ = _fit_score(task, X_tr_solo, y_tr, X_te_solo, y_te,
                             family, seasons_tr, seed)

        rows.append({
            "test_season": int(season),
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "positives": int(y_te.sum()) if task == "classification" else None,
            "scored": price_only is not None and full is not None,
            "price_only": round(price_only, 4) if price_only is not None else None,
            "price_plus_signal": round(full, 4) if full is not None else None,
            "signal_alone": round(solo, 4) if solo is not None else None,
            "increment": (round(full - price_only, 4)
                          if None not in (full, price_only) else None),
            # Standardised, so its sign is readable and its size comparable
            # across signals. Empty for the tree family, which has no coefficient.
            "signal_coefficient": (round(float(coefs[signal]), 4)
                                   if signal in coefs else None),
        })

    return _verdict(signal, outcome, task, family, baseline, rows)


def _verdict(signal: str, outcome: str, task: str, family: str,
             baseline: str, rows: list[dict]) -> dict:
    """Apply §17.1's pre-registered thresholds. No thresholds are set here."""
    scored = [r for r in rows if r.get("scored") and r.get("increment") is not None]
    increments = [r["increment"] for r in scored]
    coefficients = [r["signal_coefficient"] for r in scored
                    if r.get("signal_coefficient") is not None]

    expected = SIGNALS[signal]["undervalued_direction"]
    # For the 6b signals the theorised direction is "more of it predicts more
    # appreciation", which is the positive convention -- they are not residuals
    # and there is no price inside them to flip the sign.
    # For a growth or sale outcome, "undervalued" should predict MORE of it.
    # A residual is negative when a player is underpaid, so the theory wants a
    # negative coefficient; a model margin is positive when the model likes him,
    # so the theory wants a positive one.
    wanted_sign = -1.0 if expected == "negative" else 1.0
    aligned = [c for c in coefficients if np.sign(c) == wanted_sign]

    return {
        "signal": signal,
        "outcome": outcome,
        "outcome_label": OUTCOMES[outcome]["label"],
        "task": task,
        "metric": "r2" if task == "regression" else "auc",
        "family": family,
        "baseline": baseline,
        # The section 17.1 verdict is defined against the price baseline. The
        # age-controlled one is a diagnostic and is never substituted for it.
        "pre_registered": SIGNALS[signal]["pre_registered"] and baseline == "price",
        "phase": SIGNALS[signal].get("phase", "6"),
        "by_fold": rows,
        "folds_scored": len(scored),
        "folds_positive": sum(1 for v in increments if v > 0),
        "mean_increment": round(float(np.mean(increments)), 4) if increments else None,
        "min_increment": round(float(min(increments)), 4) if increments else None,
        "max_increment": round(float(max(increments)), 4) if increments else None,
        "mean_price_only": (round(float(np.mean([r["price_only"] for r in scored])), 4)
                            if scored else None),
        "mean_signal_alone": (round(float(np.mean(
            [r["signal_alone"] for r in scored if r["signal_alone"] is not None])), 4)
            if any(r["signal_alone"] is not None for r in scored) else None),
        "coefficient_signs_match_theory": f"{len(aligned)}/{len(coefficients)}"
                                          if coefficients else None,
        "expected_coefficient_sign": expected,
    }


def apply_thresholds(cfg: Config, result: dict) -> dict:
    """PASS / WEAK / FAIL, and materiality, from the pre-registered settings."""
    min_positive = int(cfg.require("evaluation", "signal", "min_positive_folds"))
    materiality = float(cfg.require("evaluation", "signal", "materiality"))

    mean = result["mean_increment"]
    positive = result["folds_positive"]
    scored = result["folds_scored"]

    if mean is None or scored == 0:
        verdict, note = "NOT SCOREABLE", "no fold had enough rows"
    elif mean <= 0:
        verdict, note = "FAIL", "the signal does not improve on the price alone"
    elif positive >= min(min_positive, scored):
        verdict, note = "PASS", "positive on the mean and in almost every fold"
    else:
        verdict = "WEAK"
        note = (f"positive on the mean but in only {positive} of {scored} folds "
                f"-- unstable, and §17.1 says an unstable increment is not a "
                f"signal")

    material = bool(mean is not None and abs(mean) >= materiality)
    return {**result, "verdict": verdict, "verdict_note": note,
            "material": material,
            "materiality_threshold": materiality,
            "min_positive_folds_required": min(min_positive, scored) if scored else None,
            "immaterial_note": (None if material else
                                f"increment below {materiality} of "
                                f"{result['metric'].upper()}; §17.1 forbids "
                                f"describing this as a finding")}


# --------------------------------------------------------------------------
# §17.2 -- the Track 1 consequence
# --------------------------------------------------------------------------

def track_1_verdict(results: list[dict]) -> dict:
    """Is Track 1 a product or a control? Decided by §17.2, not here.

    The rule, fixed before any of this ran: if neither Track 1 signal reaches
    PASS on any pre-registered forward outcome, Track 1 is reported as a control
    — in the same places its R² appears, in the same language Track 2 gets, and
    as a headline rather than a caveat.
    """
    track_1 = [r for r in results
               if SIGNALS[r["signal"]]["track"] == 1 and r["pre_registered"]
               and r["family"] == "linear" and r["baseline"] == "price"
               # A post-hoc Phase 6b signal must not be able to decide a
               # pre-registered verdict, in either direction.
               and SIGNALS[r["signal"]].get("phase", "6") == "6"]
    passing = [r for r in track_1 if r["verdict"] == "PASS"]
    material = [r for r in passing if r["material"]]

    is_control = len(passing) == 0
    return {
        "signals_tested": sorted({r["signal"] for r in track_1}),
        "comparisons": len(track_1),
        "passing": [f"{r['signal']} -> {r['outcome']}" for r in passing],
        "passing_and_material": [f"{r['signal']} -> {r['outcome']}" for r in material],
        "track_1_is_a_control": is_control,
        "consequence": (
            "§17.2: neither Track 1 signal carries out-of-sample information "
            "beyond the price on any pre-registered outcome. Track 1 is reported "
            "as a CONTROL, not a product, in README, MODEL_CARD, "
            "EXECUTIVE_SUMMARY and METHODOLOGY; no Opportunity Score component "
            "may be derived from it; and the Phase 6 review states it as a "
            "headline finding."
            if is_control else
            "§17.2: at least one Track 1 signal reaches PASS, so the control "
            "framing is not used. The increment is reported with its fold "
            "spread and its materiality verdict, and is not described as large "
            "unless it is."),
    }


# --------------------------------------------------------------------------

def run(cfg: Config, panel: pd.DataFrame) -> dict:
    seed = int(cfg.require("project", "random_seed"))
    results = []
    for family in ("linear", "tree"):
        for baseline in BASELINES:
            for signal in SIGNALS:
                if signal not in panel.columns:
                    log.warning("%s absent from the panel -- skipped", signal)
                    continue
                for outcome in OUTCOMES:
                    result = apply_thresholds(cfg, compare(
                        panel, signal, outcome, seed, family, baseline))
                    results.append(result)
                    if family == "linear":
                        log.info("%-14s %-20s %-26s %-4s inc %+.4f (%s/%s +) "
                                 "%-5s%s  signs %s",
                                 baseline, signal, outcome, result["metric"],
                                 result["mean_increment"] or 0.0,
                                 result["folds_positive"], result["folds_scored"],
                                 result["verdict"],
                                 "" if result["material"] else " [immat]",
                                 result["coefficient_signs_match_theory"])

    verdict = track_1_verdict(results)
    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "primary_family": "linear",
        "family_note": (
            "The primary estimator is regularised linear: the quantity of "
            "interest is a small increment, and a low-variance estimator "
            "measures a small quantity better. The gradient-boosted variant is "
            "fitted alongside so the verdict does not rest on a family choice. "
            "Where the two disagree, the disagreement is the result."),
        "signals": {k: v for k, v in SIGNALS.items()},
        "outcomes": {k: {kk: vv for kk, vv in v.items() if kk != "restrict"}
                     for k, v in OUTCOMES.items()},
        "baselines": {k: list(v) for k, v in BASELINES.items()},
        "price_baseline": {
            "columns": list(PRICE_COLUMNS),
            "note": ("The strong form of 'pick cheap players': BOTH observed "
                     "prices plus a missingness indicator for each, because "
                     "§10.3 established that a missing market value is itself "
                     "informative and hiding it would weaken the opponent."),
        },
        "comparisons": results,
        "track_1": verdict,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)

    path = cfg.path("processed") / "oos_predictions.parquet"
    if not path.exists():
        raise SystemExit("run `python -m src.evaluation.oos` first")
    panel = pd.read_parquet(path)

    out = run(cfg, panel)
    jsonio.write(out, cfg.path("reports") / "undervaluation_signal.json")
    log.info("wrote %s", cfg.path("reports") / "undervaluation_signal.json")

    v = out["track_1"]
    log.info("=== §17.2 ===")
    log.info("Track 1 comparisons passing: %s", v["passing"] or "none")
    log.info("TRACK 1 IS A %s", "CONTROL" if v["track_1_is_a_control"] else "PRODUCT")


if __name__ == "__main__":
    main()
