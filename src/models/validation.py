"""Rolling-origin validation, and the coverage confound the Phase 4 gate blocked on.

Brief §24 asks for temporal validation. The folds are expanding-window: train on
every season up to S, test on S+1, never the reverse and never a random split. A
random split would let a model learn 2023 in order to predict 2019, which is not
a question anyone will ever ask it.

The coverage confound
---------------------

**Track 2's label coverage runs 23.3% in 2015 to 67.3% in 2023.** It nearly
triples across exactly the folds validation uses, so a fold-level performance
trend and a fold-level coverage trend are confounded by construction. "The model
improves in later folds" and "later folds are easier because more of the
population is labelled" produce the same table.

METHODOLOGY §15.2 makes separating them a gate condition, and this module
implements the three tests it requires:

1. :func:`fold_metrics` puts label coverage **in the same row** as every metric,
   so the two can never be read apart.
2. :func:`coverage_matched_comparison` re-evaluates each late fold on a subset
   thinned to an early fold's coverage level, and reports whether the trend
   survives.
3. :func:`composition_shift` compares *who* is in the labelled set across folds,
   not just how many. §10.3 established that match status is informative — a
   14.6pp gap between players who stay in MLS and players who exit — so rising
   coverage may be adding a systematically different population. That is a
   different problem from a size effect and has a different remedy.

Track 1 is the control: its label coverage is roughly flat (65.9% → 63.8%), so a
trend there is not a coverage artefact.

A dependence this does not remove
---------------------------------

A player appears in several seasons, so the same player can be in a training
fold and a test fold in different years. That is temporally legitimate — it is
predicting his future from his past — but it makes fold errors correlated within
a player, so a fold's standard error is optimistic. Reported, not corrected;
the alternative is discarding the repeated-measures structure that makes the
panel a panel.

Usage: imported by :mod:`src.models.train`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from src.utils.logging import get_logger

log = get_logger(__name__)

# Minimum training seasons before a fold is scored. Four is the smallest number
# that lets a trailing-3-season feature exist for most of the training rows.
MIN_TRAIN_SEASONS = 4

# Below this many labelled test rows a fold's metrics are reported but marked
# unreliable rather than quietly averaged in.
MIN_TEST_ROWS = 50

# Total metric movement across the scored folds below which a "trend" is not
# worth the word. Set at 0.05 -- five points of R2 or AUC across the whole
# panel -- because a slope that survives a robustness check and moves nothing
# is still not a finding.
MATERIAL_TREND = 0.05


@dataclass(frozen=True)
class Fold:
    train_seasons: tuple[int, ...]
    test_season: int

    @property
    def name(self) -> str:
        return f"{self.train_seasons[0]}-{self.train_seasons[-1]}→{self.test_season}"


def rolling_origin(seasons: list[int], min_train: int = MIN_TRAIN_SEASONS) -> list[Fold]:
    """Expanding-window folds over the ordered seasons present."""
    ordered = sorted(set(int(s) for s in seasons))
    return [Fold(tuple(ordered[:i]), ordered[i])
            for i in range(min_train, len(ordered))]


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """R², MAE and RMSE, plus the two things R² alone hides.

    ``r2`` is computed against the TEST fold's own mean, which is the standard
    definition and is also the one that can go negative — a model worse than
    predicting the mean. That is a result worth being able to state.
    """
    if len(y_true) == 0:
        return {"n": 0, "r2": None, "mae": None, "rmse": None}
    return {
        "n": int(len(y_true)),
        "r2": round(float(skm.r2_score(y_true, y_pred)), 4),
        "mae": round(float(skm.mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(skm.mean_squared_error(y_true, y_pred))), 4),
    }


def classification_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """AUC, average precision and Brier score.

    Average precision is reported beside AUC because the positive rate is 15.6%
    and AUC is optimistic about imbalanced problems in a way a shortlist user
    would feel. Brier is there because a probability that ranks well and is
    badly calibrated is still unusable for a decision.
    """
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return {"n": int(len(y_true)), "auc": None, "average_precision": None,
                "brier": None, "positive_rate": None}
    return {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "positive_rate": round(float(y_true.mean()), 4),
        "auc": round(float(skm.roc_auc_score(y_true, y_score)), 4),
        "average_precision": round(float(skm.average_precision_score(y_true, y_score)), 4),
        "brier": round(float(skm.brier_score_loss(y_true, y_score)), 4),
    }


def score(task: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return (regression_metrics(y_true, y_pred) if task == "regression"
            else classification_metrics(y_true, y_pred))


# --------------------------------------------------------------------------
# label coverage -- reported WITH the metrics, never in a separate table
# --------------------------------------------------------------------------

def label_coverage_by_season(frame: pd.DataFrame, target: str,
                             horizon: int) -> pd.Series:
    """Share of the eligible population whose label exists, per feature season.

    The denominator is the modelling population whose horizon has arrived. The
    numerator is those with a label. This is the quantity that triples across
    Track 2's panel, and it travels beside every metric this module produces.
    """
    eligible = frame[frame["in_population"]
                     & frame[f"horizon_reached_t{horizon}"].astype(bool)]
    return eligible.groupby("season")[target].apply(lambda s: float(s.notna().mean()))


def fold_metrics(task: str, folds: list[Fold], y_true: dict[int, np.ndarray],
                 y_pred: dict[int, np.ndarray], coverage: pd.Series) -> pd.DataFrame:
    """One row per fold, with label coverage in the same row as the metrics.

    METHODOLOGY §15.2 requires adjacency: a reader must not be able to look at
    the metric trend without the coverage trend in view. Putting them in
    separate tables is how a coverage artefact becomes a modelling claim.
    """
    rows = []
    for fold in folds:
        s = fold.test_season
        m = score(task, y_true[s], y_pred[s])
        rows.append({
            "test_season": s,
            "train_seasons": f"{fold.train_seasons[0]}-{fold.train_seasons[-1]}",
            "label_coverage": round(float(coverage.get(s, np.nan)), 4),
            "reliable": m["n"] >= MIN_TEST_ROWS,
            **m,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# the two confound tests
# --------------------------------------------------------------------------

def coverage_matched_comparison(
    task: str, folds: list[Fold], y_true: dict[int, np.ndarray],
    y_pred: dict[int, np.ndarray], coverage: pd.Series,
    rank: dict[int, np.ndarray], seed: int,
) -> dict:
    """Does the fold trend survive holding label coverage constant?

    The later folds have more of their population labelled. This thins each late
    fold back to the earliest fold's coverage level and re-scores it, so the
    comparison is between folds of comparable coverage rather than between a
    thin fold and a full one.

    **Which rows to drop is the whole question.** Dropping at random would model
    coverage as missing-at-random, which §10.3 says it is not: the players who
    gain coverage over time are the ones Transfermarkt started tracking, and
    tracking correlates with prominence. ``rank`` supplies a per-row prominence
    proxy — minutes played — and the thinning keeps the top of it, which
    approximates the earlier era's selection rather than a random subsample.

    This is an approximation and is labelled one. It cannot recover the exact
    2015 selection rule, only a defensible stand-in for it.
    """
    scored = [f.test_season for f in folds if len(y_true[f.test_season]) > 0]
    if len(scored) < 2:
        return {"applicable": False,
                "reason": "fewer than two scored folds"}

    baseline_season = scored[0]
    baseline_coverage = float(coverage.get(baseline_season, np.nan))
    if not np.isfinite(baseline_coverage) or baseline_coverage <= 0:
        return {"applicable": False, "reason": "no baseline coverage"}

    rows = []
    for s in scored:
        c = float(coverage.get(s, np.nan))
        keep_share = min(1.0, baseline_coverage / c) if c > 0 else 1.0
        n = len(y_true[s])
        k = max(MIN_TEST_ROWS, int(round(n * keep_share)))
        order = np.argsort(-rank[s])          # most prominent first
        idx = order[:min(k, n)]
        rows.append({
            "test_season": s,
            "label_coverage": round(c, 4),
            "kept_share": round(min(1.0, k / n), 4),
            "n_full": n,
            "n_matched": int(len(idx)),
            "full": score(task, y_true[s], y_pred[s]),
            "coverage_matched": score(task, y_true[s][idx], y_pred[s][idx]),
        })

    key = "r2" if task == "regression" else "auc"
    full_trend = _trend([r["full"].get(key) for r in rows], scored)
    matched_trend = _trend([r["coverage_matched"].get(key) for r in rows], scored)
    # The panel's coverage range and the SCORED FOLDS' coverage range are not
    # the same thing, and the difference matters. Track 2 runs 23% to 67% across
    # the panel, but the thin early seasons are only ever training data -- the
    # first scored test fold is 2019. Quoting the panel range as though it were
    # the range validation is exposed to overstates the confound.
    fold_coverage = [float(coverage.get(s, np.nan)) for s in scored]
    finite = [c for c in fold_coverage if np.isfinite(c)]
    return {
        "applicable": True,
        "metric": key,
        "baseline_season": baseline_season,
        "baseline_coverage": round(baseline_coverage, 4),
        "test_fold_coverage_range": (
            [round(min(finite), 4), round(max(finite), 4)] if finite else None),
        "panel_coverage_range": [round(float(coverage.min()), 4),
                                 round(float(coverage.max()), 4)],
        "by_fold": rows,
        "trend_full": full_trend,
        "trend_coverage_matched": matched_trend,
        "trend_span_seasons": len(scored) - 1,
        # Total movement implied over the panel, which is what a reader would
        # actually notice. A slope of 0.004 per season across five folds is 1.7
        # points of R2 -- present, and not a trend anybody should describe.
        "implied_change_full": (round(full_trend * (len(scored) - 1), 4)
                                if full_trend is not None else None),
        "trend_is_material": bool(
            full_trend is not None
            and abs(full_trend * (len(scored) - 1)) >= MATERIAL_TREND),
        # bool() is not decoration. `np.sign(...) == np.sign(...)` yields a
        # numpy bool, `and` propagates it, and `json.dumps(default=str)` turns
        # that into the STRING "False" -- which is truthy, so a failed check
        # rendered in the report as a passed one. Found in review.
        "trend_survives": bool(
            full_trend is not None and matched_trend is not None
            and np.sign(full_trend) == np.sign(matched_trend)
            and abs(matched_trend) >= 0.5 * abs(full_trend)
        ),
        "note": ("Thinning keeps the highest-minutes rows rather than a random "
                 "subsample, because coverage is not missing at random. An "
                 "approximation of the earlier era's selection, not a "
                 "reconstruction of it."),
    }


def _trend(values: list, seasons: list[int]) -> float | None:
    """Slope of a metric against the test season, per season."""
    pairs = [(s, v) for s, v in zip(seasons, values) if v is not None and np.isfinite(v)]
    if len(pairs) < 2:
        return None
    xs = np.array([p[0] for p in pairs], dtype=float)
    ys = np.array([p[1] for p in pairs], dtype=float)
    return round(float(np.polyfit(xs, ys, 1)[0]), 5)


def composition_shift(frame: pd.DataFrame, target: str, horizon: int,
                      covariates: list[str]) -> dict:
    """Is rising coverage adding more of the same players, or different ones?

    The size question and the composition question have different remedies.
    Thinning a fold fixes a size difference; it cannot fix a labelled set that
    is drawn from a systematically different part of the population.

    For each season this compares the labelled and unlabelled halves of the
    eligible population on observable covariates, as a standardised mean
    difference. A gap that is large and *changes sign or magnitude across
    seasons* means the labelled set is not a stable window on the population.
    """
    eligible = frame[frame["in_population"]
                     & frame[f"horizon_reached_t{horizon}"].astype(bool)].copy()
    eligible["_labelled"] = eligible[target].notna()

    rows = []
    for season, block in eligible.groupby("season"):
        lab = block[block["_labelled"]]
        unlab = block[~block["_labelled"]]
        entry = {"season": int(season), "n_labelled": int(len(lab)),
                 "n_unlabelled": int(len(unlab)),
                 "coverage": round(len(lab) / len(block), 4) if len(block) else None}
        for c in covariates:
            if c not in block.columns:
                continue
            a = pd.to_numeric(lab[c], errors="coerce").dropna()
            b = pd.to_numeric(unlab[c], errors="coerce").dropna()
            entry[f"smd_{c}"] = round(_smd(a, b), 4) if len(a) > 5 and len(b) > 5 else None
        rows.append(entry)

    table = pd.DataFrame(rows)
    drift = {}
    for c in covariates:
        col = f"smd_{c}"
        if col in table.columns and table[col].notna().sum() >= 2:
            values = table.loc[table[col].notna(), col]
            drift[c] = {
                "smd_first": round(float(values.iloc[0]), 4),
                "smd_last": round(float(values.iloc[-1]), 4),
                "range": round(float(values.max() - values.min()), 4),
                "always_same_sign": bool((values > 0).all() or (values < 0).all()),
            }
    return {"by_season": table.to_dict("records"), "drift": drift}


def _smd(a: pd.Series, b: pd.Series) -> float:
    """Standardised mean difference, pooled SD. Sign: labelled minus unlabelled."""
    sa, sb = a.std(ddof=1), b.std(ddof=1)
    pooled = np.sqrt(((len(a) - 1) * sa**2 + (len(b) - 1) * sb**2)
                     / max(len(a) + len(b) - 2, 1))
    if not np.isfinite(pooled) or pooled == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def repeated_player_share(player_ids: pd.Series, folds: list[Fold],
                          seasons: pd.Series) -> dict:
    """How much of each test fold is a player the training fold already saw.

    Not a leak — it is the same player in a later season, which is exactly the
    prediction being made — but it makes fold errors correlated within a player,
    so a fold's standard error is optimistic. Measured so the optimism has a
    size rather than a mention.
    """
    rows = []
    for fold in folds:
        train_players = set(player_ids[seasons.isin(fold.train_seasons)])
        test_mask = seasons == fold.test_season
        test_players = player_ids[test_mask]
        if len(test_players) == 0:
            continue
        rows.append({
            "test_season": fold.test_season,
            "test_rows": int(len(test_players)),
            "seen_in_training": int(test_players.isin(train_players).sum()),
            "share_seen": round(float(test_players.isin(train_players).mean()), 4),
        })
    return {"by_fold": rows,
            "mean_share_seen": round(float(np.mean([r["share_seen"] for r in rows])), 4)
            if rows else None}
