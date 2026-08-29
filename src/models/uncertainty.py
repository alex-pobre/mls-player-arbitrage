"""Prediction intervals, and whether they are calibrated.

The Phase 5 gate asks two questions — *does it beat the naive baseline
out-of-sample, and are the intervals calibrated?* — and the second is not a
softer version of the first. A point prediction that is right on average and an
interval that contains the truth 90% of the time when it claims 90% are
different achievements, and a recruitment tool that quotes a range is making the
second claim whether or not anyone checked it.

Method: split conformal
-----------------------

Brief §27 allows conformal or quantile methods. Split conformal is used because
its guarantee does not depend on the model being right about anything. Fit the
model on the training seasons, hold out the most recent one as a calibration
set, take the absolute residuals there, and set the interval half-width to the
appropriate quantile of them. The coverage guarantee is distribution-free and
finite-sample — under exchangeability.

**And exchangeability is exactly what a temporal panel does not have.** The
calibration season and the test season are different years of a league whose
salaries inflate and whose coverage changes. So the guarantee is a starting
point, not a result, and the point of this module is to *measure* the coverage
actually achieved rather than to quote the nominal level. Where empirical
coverage misses its nominal level, that is reported as the finding.

A second, cheaper interval is reported alongside: **normalised conformal**,
which scales each interval by a per-row difficulty estimate so that a player the
model finds hard gets a wider interval than one it finds easy. A constant-width
interval is honest on average and useless per row — it tells a scout the same
thing about a 19-year-old with 400 minutes as about a settled 28-year-old.

What is reported
----------------

* empirical coverage against nominal, per fold and pooled;
* mean and median interval width, in log units and back-transformed;
* whether coverage is within a tolerance of nominal, per fold;
* for the classifier, a calibration curve and its Brier decomposition, since a
  probability that ranks well and is badly calibrated is unusable for a decision.

Usage: imported by :mod:`src.models.train_uncertainty`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from src.utils.logging import get_logger

log = get_logger(__name__)

# Nominal levels to build and check. 80% is what a scouting report would quote;
# 90% is the stricter test and the one most likely to fail.
NOMINAL_LEVELS = (0.80, 0.90)

# A fold's coverage is "on target" if it lands within this of nominal. 5pp is
# roughly the sampling noise on a 300-row fold at 90%, so a miss outside it is
# a miss rather than a wobble.
COVERAGE_TOLERANCE = 0.05


def split_conformal_width(residuals: np.ndarray, level: float) -> float:
    """Conformal half-width from calibration residuals.

    Uses the finite-sample-corrected rank rather than the plain quantile: with
    n calibration points the guarantee needs ceil((n+1)(1-alpha))/n, and at the
    fold sizes here the correction is worth about a percentage point of
    coverage.
    """
    r = np.asarray(residuals, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return float("nan")
    n = len(r)
    k = int(np.ceil((n + 1) * level))
    if k > n:
        return float(np.max(r))
    return float(np.sort(r)[k - 1])


def normalised_conformal_width(residuals: np.ndarray, difficulty_cal: np.ndarray,
                               difficulty_test: np.ndarray, level: float
                               ) -> np.ndarray:
    """Per-row half-widths, scaled by an estimate of how hard each row is.

    ``difficulty`` is a positive per-row scale — here the model's own predicted
    absolute error, fitted on the calibration fold. A row the model expects to
    get wrong gets a wider interval, which is the behaviour a scout would expect
    and a constant width cannot provide.
    """
    d_cal = np.asarray(difficulty_cal, dtype=float)
    d_test = np.asarray(difficulty_test, dtype=float)
    floor = np.nanmedian(d_cal) * 0.1 if np.isfinite(np.nanmedian(d_cal)) else 1.0
    d_cal = np.where(np.isfinite(d_cal) & (d_cal > floor), d_cal, floor)
    d_test = np.where(np.isfinite(d_test) & (d_test > floor), d_test, floor)
    scaled = np.abs(residuals) / d_cal
    q = split_conformal_width(scaled, level)
    return q * d_test


def interval_metrics(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                     level: float) -> dict:
    """Empirical coverage and width, against what the interval claimed."""
    y = np.asarray(y_true, dtype=float)
    ok = np.isfinite(y) & np.isfinite(lower) & np.isfinite(upper)
    if ok.sum() == 0:
        return {"n": 0, "nominal": level, "empirical_coverage": None}
    inside = (y[ok] >= lower[ok]) & (y[ok] <= upper[ok])
    width = upper[ok] - lower[ok]
    empirical = float(inside.mean())
    return {
        "n": int(ok.sum()),
        "nominal": level,
        "empirical_coverage": round(empirical, 4),
        "coverage_error": round(empirical - level, 4),
        "on_target": bool(abs(empirical - level) <= COVERAGE_TOLERANCE),
        "mean_width_log": round(float(width.mean()), 4),
        "median_width_log": round(float(np.median(width)), 4),
        # Back-transformed: the interval as a MULTIPLICATIVE factor, which is
        # what a log-scale width actually means to a reader.
        "median_width_as_multiple": round(float(np.exp(np.median(width))), 2),
    }


def conformal_for_fold(y_cal: np.ndarray, pred_cal: np.ndarray,
                       y_test: np.ndarray, pred_test: np.ndarray,
                       difficulty_cal: np.ndarray | None = None,
                       difficulty_test: np.ndarray | None = None) -> dict:
    """Both interval flavours for one fold, at every nominal level."""
    residuals = np.abs(np.asarray(y_cal, dtype=float) - np.asarray(pred_cal, dtype=float))
    out = {}
    for level in NOMINAL_LEVELS:
        half = split_conformal_width(residuals, level)
        constant = interval_metrics(y_test, pred_test - half, pred_test + half, level)
        entry = {"constant_width": constant}
        if difficulty_cal is not None and difficulty_test is not None:
            halves = normalised_conformal_width(
                residuals, difficulty_cal, difficulty_test, level)
            entry["normalised"] = interval_metrics(
                y_test, pred_test - halves, pred_test + halves, level)
        out[f"{int(level * 100)}"] = entry
    return out


def summarise_coverage(by_fold: dict[int, dict]) -> dict:
    """Pooled verdict per nominal level: is the interval calibrated or not?"""
    out = {}
    for level in NOMINAL_LEVELS:
        key = f"{int(level * 100)}"
        for flavour in ("constant_width", "normalised"):
            entries = [f[key][flavour] for f in by_fold.values()
                       if key in f and flavour in f[key]
                       and f[key][flavour]["empirical_coverage"] is not None]
            if not entries:
                continue
            weights = np.array([e["n"] for e in entries], dtype=float)
            cov = np.array([e["empirical_coverage"] for e in entries], dtype=float)
            pooled = float(np.average(cov, weights=weights))
            out[f"{key}_{flavour}"] = {
                "nominal": level,
                "pooled_empirical_coverage": round(pooled, 4),
                "coverage_error": round(pooled - level, 4),
                "folds_on_target": f"{sum(e['on_target'] for e in entries)}/{len(entries)}",
                "per_fold": {int(s): f[key][flavour]["empirical_coverage"]
                             for s, f in by_fold.items()
                             if key in f and flavour in f[key]},
                "median_width_as_multiple": round(
                    float(np.median([e["median_width_as_multiple"] for e in entries])), 2),
                "calibrated": bool(abs(pooled - level) <= COVERAGE_TOLERANCE),
            }
    return out


# --------------------------------------------------------------------------
# classification calibration
# --------------------------------------------------------------------------

def isotonic_recalibrate(prob_cal: np.ndarray, y_cal: np.ndarray,
                         prob_test: np.ndarray) -> np.ndarray | None:
    """Map raw scores onto calibrated probabilities, fitted on a held-out season.

    The classifier ranks well and its raw scores are not probabilities — a gap
    of up to 26 percentage points between what it says and what happens. Isotonic
    regression fixes the mapping without touching the ranking: it is monotone, so
    AUC is unchanged by construction, and only the numbers attached to the order
    move.

    Fitted on a **held-out training season**, never on the test fold. Calibrating
    on the data you then measure calibration against is how a badly calibrated
    model is made to look calibrated.

    Isotonic rather than Platt scaling because the miscalibration here is not a
    monotone sigmoid distortion — it is largest in the middle of the range — and
    Platt can only fix the shapes it can express.
    """
    from sklearn.isotonic import IsotonicRegression

    y = np.asarray(y_cal, dtype=float)
    p = np.asarray(prob_cal, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 50 or len(np.unique(y[ok])) < 2:
        return None
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p[ok], y[ok])
    return iso.predict(np.asarray(prob_test, dtype=float))


def probability_calibration(y_true: np.ndarray, y_prob: np.ndarray,
                            bins: int = 10) -> dict:
    """Calibration curve and the Brier decomposition.

    A shortlist ranker can be excellent at ordering and still say "40%" about
    events that happen 15% of the time. Ranking is what AUC measures; this is
    the other half, and it is the half a decision uses.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) < 50 or len(np.unique(y)) < 2:
        return {"n": int(len(y)), "usable": False}

    frac_pos, mean_pred = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    base = float(y.mean())
    brier = float(np.mean((p - y) ** 2))
    # Murphy decomposition on the same bins as the curve.
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    reliability = resolution = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.sum() == 0:
            continue
        w = sel.sum() / len(y)
        reliability += w * (p[sel].mean() - y[sel].mean()) ** 2
        resolution += w * (y[sel].mean() - base) ** 2
    return {
        "n": int(len(y)),
        "usable": True,
        "base_rate": round(base, 4),
        "brier": round(brier, 4),
        "brier_skill_vs_base_rate": round(1 - brier / (base * (1 - base)), 4),
        "reliability": round(float(reliability), 5),
        "resolution": round(float(resolution), 5),
        "curve": [{"mean_predicted": round(float(m), 4),
                   "observed_frequency": round(float(f), 4)}
                  for m, f in zip(mean_pred, frac_pos)],
        "max_absolute_gap": round(float(np.max(np.abs(mean_pred - frac_pos))), 4),
    }
