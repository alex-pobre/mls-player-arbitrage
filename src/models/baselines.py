"""The naive baselines. Beating these is the Phase 5 gate condition.

DISCOVERY §8.2 recorded the hazard before any model existed: *"If the
compensation-progression target is used, current salary is mechanically related
to future salary (contracts, raises, options). The naive 'previous salary'
baseline is therefore strong and must be beaten, not merely reported
alongside."* METHODOLOGY §15.1 makes that a gate condition with **0.087** — what
salary adds over performance on the market-value target — as the stated
reference point.

So the baselines are not a courtesy. They are the thing the models are on trial
against, and they are built first, deliberately, before any model exists to
flatter.

Which "previous salary"?
------------------------

The target is compensation in season **T+2**. The salary *"previously"* known is
therefore the one joined as-of the prediction date — `guaranteed_compensation` —
not the value from a season before that. Both are built, and the as-of one is
the primary bar, because it is the stronger opponent and the one a sceptic would
name.

Fitted, not carried
-------------------

A first version of this module predicted the target by copying the earlier log
salary forward unchanged. It scored **R² = −0.40**: worse than predicting the
training mean, because MLS compensation inflates and a carried value is
systematically low two seasons later. Beating that would have proved nothing —
it is a straw man, and this module's own instruction is that choosing a weak
opponent is choosing an opponent.

The honest form fits a **univariate regression of the target on that one
column**, per fold, on the training seasons only. It gets an intercept and a
slope, so the level shift is handled and what remains is exactly the question
worth asking: *does knowing everything else about the player beat knowing his
current price?* Both forms are reported; the fitted one is the bar.

The four families
-----------------

``salary_at_prediction_date`` / ``market_value_at_prediction_date``
    The as-of value, carried and fitted. **The fitted form is the primary bar.**

``salary_one_year_earlier`` / ``market_value_one_year_earlier``
    The lagged value. Weaker, and reported so that beating the weaker one
    cannot be mistaken for clearing the bar.

``age_and_performance``
    A small ridge on age, minutes and on-ball value — no monetary feature at
    all. The complement of the persistence baselines: if the full model cannot
    beat *this*, the features are not doing work either.

``trivial``
    The training fold's mean, or its base rate. The floor. A model below it is
    worse than knowing nothing, which R² can and does report as negative.

Every baseline is fitted per fold on the training seasons only, like any other
model, so the comparison is like for like.

Usage: imported by :mod:`src.models.train`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from src.utils.logging import get_logger

log = get_logger(__name__)

# Which column carries "the same quantity, earlier" for each target, and under
# what name. A baseline that predicted compensation from a previous VALUATION
# would be a different and much weaker claim, so the pairing is explicit rather
# than inferred from a name.
#
# Order matters: the FIRST entry is the primary bar for that target.
PERSISTENCE_COLUMNS: dict[str, tuple[tuple[str, str], ...]] = {
    "target_log_comp": (
        ("salary_at_prediction_date", "guaranteed_compensation"),
        ("salary_one_year_earlier", "guaranteed_compensation_prev"),
    ),
    "target_log_mv": (
        ("market_value_at_prediction_date", "market_value_eur"),
        ("market_value_one_year_earlier", "market_value_eur_prev"),
    ),
}

# The performance-only baseline's features. Deliberately short: it is meant to
# be a floor built from things a scout would name, not a second full model.
AGE_PERFORMANCE_FEATURES = (
    "age_at_league_year_end",
    "age_squared",
    "minutes_played",
    "minutes_share_of_available",
    "ga_total_p90",
    "xgoals_plus_xassists_p90",
    "seasons_observed_to_date",
)


def _log1p(values: pd.Series) -> np.ndarray:
    v = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return np.log1p(np.where(v < 0, np.nan, v))


def persistence(frame: pd.DataFrame, y: pd.Series, task: str, column: str,
                train_idx: np.ndarray, test_idx: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray] | None:
    """Predict the target from one earlier observation of the same quantity.

    Returns ``(carried, fitted)``. ``carried`` copies the log value forward;
    ``fitted`` regresses the target on it using the training fold, so the level
    shift between now and T+k is absorbed instead of being scored as error.

    Where the earlier value is missing the training fold's median stands in, so
    the baseline is defined on every row a model is scored on. Scoring a
    baseline only where it happens to be available would let it pick its own
    test set.
    """
    if column not in frame.columns:
        return None
    values = _log1p(frame[column])
    fallback = np.nanmedian(values[train_idx])
    if not np.isfinite(fallback):
        return None

    filled = np.where(np.isfinite(values), values, fallback)
    carried = filled[test_idx]

    tr = filled[train_idx].reshape(-1, 1)
    te = filled[test_idx].reshape(-1, 1)
    if task == "regression":
        model = LinearRegression().fit(tr, y.iloc[train_idx])
        fitted = model.predict(te)
    else:
        if y.iloc[train_idx].nunique() < 2:
            return None
        model = LogisticRegression(max_iter=2000).fit(tr, y.iloc[train_idx])
        fitted = model.predict_proba(te)[:, 1]
    return carried, fitted


def age_and_performance(X: pd.DataFrame, y: pd.Series, task: str,
                        train_idx: np.ndarray, test_idx: np.ndarray,
                        seed: int) -> np.ndarray | None:
    """A small model on age, minutes and on-ball value. No monetary feature."""
    columns = [c for c in AGE_PERFORMANCE_FEATURES if c in X.columns]
    if not columns:
        return None
    tr, te = X.iloc[train_idx][columns], X.iloc[test_idx][columns]
    medians = tr.median()
    tr = tr.fillna(medians).fillna(0.0)
    te = te.fillna(medians).fillna(0.0)

    scaler = StandardScaler().fit(tr)
    tr_s, te_s = scaler.transform(tr), scaler.transform(te)

    if task == "regression":
        model = Ridge(alpha=1.0, random_state=seed).fit(tr_s, y.iloc[train_idx])
        return model.predict(te_s)
    model = LogisticRegression(max_iter=2000, random_state=seed)
    model.fit(tr_s, y.iloc[train_idx])
    return model.predict_proba(te_s)[:, 1]


def trivial(y: pd.Series, train_idx: np.ndarray, test_idx: np.ndarray) -> np.ndarray:
    """The training fold's mean, or its base rate. The floor."""
    return np.full(len(test_idx), float(y.iloc[train_idx].mean()))


def all_baselines(frame: pd.DataFrame, X: pd.DataFrame, y: pd.Series, task: str,
                  target: str, train_idx: np.ndarray, test_idx: np.ndarray,
                  seed: int) -> dict[str, np.ndarray]:
    """Every baseline that applies to this target, predicted on the test fold."""
    out: dict[str, np.ndarray] = {"trivial": trivial(y, train_idx, test_idx)}

    ap = age_and_performance(X, y, task, train_idx, test_idx, seed)
    if ap is not None:
        out["age_and_performance"] = ap

    prefix = target.rsplit("_t", 1)[0]
    for name, column in PERSISTENCE_COLUMNS.get(prefix, ()):
        pair = persistence(frame, y, task, column, train_idx, test_idx)
        if pair is None:
            continue
        carried, fitted = pair
        out[f"{name}_carried"] = carried
        out[f"{name}_fitted"] = fitted
    return out


def primary_baseline(target: str) -> str:
    """The baseline the gate requires be beaten, for this target.

    The FITTED form of the as-of value: the strongest naive opponent, and the
    one DISCOVERY §8.2 names. Where no persistence baseline exists — the
    transfer targets, since "did he move before" is not the same quantity as
    "will he move" — the bar falls back to the performance-only model, which is
    the strongest remaining thing that is not the model itself.
    """
    prefix = target.rsplit("_t", 1)[0]
    pairs = PERSISTENCE_COLUMNS.get(prefix)
    return f"{pairs[0][0]}_fitted" if pairs else "age_and_performance"


def is_baseline(name: str) -> bool:
    """Whether a result row is a baseline rather than a model under test."""
    if name in ("trivial", "age_and_performance"):
        return True
    return any(name.startswith(n) for pairs in PERSISTENCE_COLUMNS.values()
               for n, _ in pairs)
