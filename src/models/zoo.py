"""The models themselves, and the search space they are allowed.

Brief §22 asks for baselines, then regularised linear models, then GBDTs.
DISCOVERY §9.4 attached a warning that shapes every choice here: *"With 4–8
cohorts, hyperparameter search will overfit the validation scheme. Recommend a
fixed, small search space, strong priors toward regularisation, and reporting
fold-level variance rather than only means."*

So the search space is deliberately tiny — three alphas, two depths — and it is
searched **inside each training fold** by an inner split, never against the test
fold. A grid tuned on the test folds and then reported on them is the most
common way a temporal validation quietly becomes an in-sample fit, and with nine
folds there is not enough evidence to notice it happening.

The linear models exist to be interpretable and the tree models to be strong.
Both are reported, because a GBDT that beats a ridge by 0.01 R² and cannot be
explained to a sporting director is not obviously the better answer.

Usage: imported by :mod:`src.models.train`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from src.utils.logging import get_logger

log = get_logger(__name__)

try:
    import lightgbm as lgb
    HAVE_LGB = True
except ImportError:  # pragma: no cover - exercised only in a stripped env
    HAVE_LGB = False

# Small on purpose. See the module docstring: with nine folds, a large grid
# finds the validation scheme rather than the signal.
RIDGE_ALPHAS = (1.0, 10.0, 100.0)
ELASTICNET_ALPHAS = (0.01, 0.1, 1.0)
ELASTICNET_L1_RATIO = 0.5
LGB_LEAVES = (7, 15)
LGB_ESTIMATORS = 400
LGB_LEARNING_RATE = 0.05
LGB_MIN_CHILD = 30          # strong prior toward regularisation, per §9.4


@dataclass
class Fitted:
    """A fitted model and the predictions it made on one test fold."""

    name: str
    family: str                 # "linear" | "tree"
    predictions: np.ndarray
    chosen_params: dict
    feature_names: list[str]
    coefficients: np.ndarray | None = None
    importances: np.ndarray | None = None


def _inner_split(n: int, seasons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hold out the LAST training season to choose hyperparameters.

    A random inner split would let the search see seasons after the ones it
    validates on, which is the same mistake at one level down. Holding out the
    most recent training season keeps the inner problem the same shape as the
    outer one.
    """
    order = np.sort(np.unique(seasons))
    if len(order) < 2:
        idx = np.arange(n)
        return idx, idx
    holdout = order[-1]
    inner_train = np.flatnonzero(seasons != holdout)
    inner_valid = np.flatnonzero(seasons == holdout)
    if len(inner_train) == 0 or len(inner_valid) == 0:
        idx = np.arange(n)
        return idx, idx
    return inner_train, inner_valid


def _select(candidates: list, fit_predict: Callable, y: pd.Series,
            inner_train: np.ndarray, inner_valid: np.ndarray,
            task: str) -> object:
    """Pick the candidate with the best inner-validation score."""
    best, best_score = candidates[0], -np.inf
    for candidate in candidates:
        try:
            pred = fit_predict(candidate, inner_train, inner_valid)
        except Exception as exc:                      # pragma: no cover
            log.warning("candidate %s failed on the inner split: %s", candidate, exc)
            continue
        truth = y.iloc[inner_valid]
        if task == "regression":
            s = -float(np.mean((truth - pred) ** 2))
        else:
            from sklearn.metrics import roc_auc_score
            s = (float(roc_auc_score(truth, pred))
                 if truth.nunique() > 1 else -np.inf)
        if s > best_score:
            best, best_score = candidate, s
    return best


# --------------------------------------------------------------------------
# linear
# --------------------------------------------------------------------------

def fit_linear(name: str, X_train: pd.DataFrame, y_train: pd.Series,
               X_test: pd.DataFrame, seasons_train: np.ndarray,
               task: str, seed: int) -> Fitted:
    """Ridge, elastic net, or regularised logistic regression.

    Standardised first, because a penalty applied to unstandardised coefficients
    penalises features for their units rather than their contribution.
    """
    scaler = StandardScaler().fit(X_train)
    tr = pd.DataFrame(scaler.transform(X_train), columns=X_train.columns)
    te = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    inner_train, inner_valid = _inner_split(len(tr), seasons_train)

    if task == "regression":
        alphas = RIDGE_ALPHAS if name == "ridge" else ELASTICNET_ALPHAS

        def make(alpha):
            return (Ridge(alpha=alpha, random_state=seed) if name == "ridge"
                    else ElasticNet(alpha=alpha, l1_ratio=ELASTICNET_L1_RATIO,
                                    random_state=seed, max_iter=5000))

        def fit_predict(alpha, itr, iva):
            m = make(alpha).fit(tr.iloc[itr], y_train.iloc[itr])
            return m.predict(tr.iloc[iva])

        alpha = _select(list(alphas), fit_predict, y_train,
                        inner_train, inner_valid, task)
        model = make(alpha).fit(tr, y_train)
        return Fitted(name=name, family="linear", predictions=model.predict(te),
                      chosen_params={"alpha": alpha},
                      feature_names=list(tr.columns),
                      coefficients=model.coef_.copy())

    def fit_predict_clf(C, itr, iva):
        m = LogisticRegression(C=C, max_iter=3000, random_state=seed)
        m.fit(tr.iloc[itr], y_train.iloc[itr])
        return m.predict_proba(tr.iloc[iva])[:, 1]

    C = _select([0.01, 0.1, 1.0], fit_predict_clf, y_train,
                inner_train, inner_valid, task)
    model = LogisticRegression(C=C, max_iter=3000, random_state=seed).fit(tr, y_train)
    return Fitted(name=name, family="linear",
                  predictions=model.predict_proba(te)[:, 1],
                  chosen_params={"C": C}, feature_names=list(tr.columns),
                  coefficients=model.coef_.ravel().copy())


# --------------------------------------------------------------------------
# trees
# --------------------------------------------------------------------------

def fit_tree(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame,
             seasons_train: np.ndarray, task: str, seed: int) -> Fitted | None:
    """LightGBM, with nulls passed through rather than imputed.

    ``min_child_samples`` is set well above the library default: DISCOVERY §9.4
    asks for a strong prior toward regularisation, and with ~2,000 training rows
    the default lets a leaf fit a handful of players.
    """
    if not HAVE_LGB:
        log.warning("lightgbm not installed -- tree models skipped")
        return None

    inner_train, inner_valid = _inner_split(len(X_train), seasons_train)
    objective = "regression" if task == "regression" else "binary"

    def make(leaves):
        Model = lgb.LGBMRegressor if task == "regression" else lgb.LGBMClassifier
        return Model(objective=objective, n_estimators=LGB_ESTIMATORS,
                     learning_rate=LGB_LEARNING_RATE, num_leaves=leaves,
                     min_child_samples=LGB_MIN_CHILD, subsample=0.8,
                     subsample_freq=1, colsample_bytree=0.8,
                     reg_lambda=1.0, random_state=seed, verbose=-1)

    def fit_predict(leaves, itr, iva):
        m = make(leaves).fit(X_train.iloc[itr], y_train.iloc[itr])
        return (m.predict(X_train.iloc[iva]) if task == "regression"
                else m.predict_proba(X_train.iloc[iva])[:, 1])

    leaves = _select(list(LGB_LEAVES), fit_predict, y_train,
                     inner_train, inner_valid, task)
    model = make(leaves).fit(X_train, y_train)
    predictions = (model.predict(X_test) if task == "regression"
                   else model.predict_proba(X_test)[:, 1])
    return Fitted(name="lightgbm", family="tree", predictions=predictions,
                  chosen_params={"num_leaves": leaves},
                  feature_names=list(X_train.columns),
                  importances=model.feature_importances_.astype(float))
