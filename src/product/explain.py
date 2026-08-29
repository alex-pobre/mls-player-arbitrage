"""Model explainability (brief §28) — associations, never causes.

Brief §28 is specific about the wording and the reason for it. A SHAP value says
how much a feature moved *this model's prediction* for *this row*, given the
other features. It does not say the feature moved the player's value, and the
distance between those two statements is the whole of §28.

So every explanation this module emits is phrased **"the model associates X with
a higher/lower predicted value"**, and the phrasing is generated rather than left
to whoever writes the template. A causal reading is a defect, and the way to stop
it is to make the non-causal phrasing the only one available.

Exact TreeSHAP, and no second model
-----------------------------------

LightGBM computes exact SHAP values for its own trees through
``predict(pred_contrib=True)``. That matters beyond convenience: an explanation
produced by a *surrogate* model explains the surrogate, and the reader has no way
to tell. These contributions are the model's own arithmetic — they sum exactly to
the prediction, and that identity is asserted by a test rather than assumed.

The correlated-feature warning, made concrete
---------------------------------------------

§28 asks that attribution among correlated features be explained. This project
has measured that correlation rather than gesturing at it: §19 found variance
inflation severe enough to make individual coefficients unreadable, and Phase 5
dropped three exact duplicates. So contributions are reported **grouped by
feature family** as the headline, with individual features underneath — because
"the monetary block moved this prediction by X" is a statement the data supports
and "`guaranteed_compensation` specifically moved it by X" is one it does not,
when three columns carry overlapping information.

Usage: imported by :mod:`src.product.scouting`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import design, diagnostics, validation, zoo
from src.utils.config import Config
from src.utils.logging import get_logger

log = get_logger(__name__)

# Human-readable names for the feature families §28 asks explanations to use.
GROUP_LABELS = {
    "monetary": "what he currently costs",
    "age": "age and career stage",
    "playing_time": "playing time",
    "attacking": "attacking output",
    "passing": "passing and possession",
    "defending_and_duels": "defensive actions",
    "team_context": "the team around him",
    "trajectory": "his trend across seasons",
    "transfermarkt_presence": "how well he is tracked externally",
    "roster_rules": "roster status and physical profile",
}

# The non-causal phrasing brief §28 requires. Generated, never hand-written at
# the call site, so a causal sentence cannot be introduced by accident.
POSITIVE = "the model associates {label} with a HIGHER predicted value for him"
NEGATIVE = "the model associates {label} with a LOWER predicted value for him"


def _group_of(column: str) -> str:
    for group, members in diagnostics.FEATURE_GROUPS.items():
        if column in members:
            return group
    return "other"


def contributions_for_season(cfg: Config, frame: pd.DataFrame, target: str,
                             season: int) -> dict | None:
    """Exact per-row SHAP contributions for one scored season.

    The model is fitted on seasons strictly before ``season`` — the same fold
    structure everything else in this project uses — so an explanation is an
    explanation of the model that would actually have made the prediction, not
    of one fitted with the answer in hand.
    """
    seed = int(cfg.require("project", "random_seed"))
    d = design.build(frame, target, goalkeepers="exclude")
    train_seasons = tuple(s for s in sorted(d.seasons.unique()) if s < season)
    if len(train_seasons) < validation.MIN_TRAIN_SEASONS:
        return None

    train_idx = np.flatnonzero(d.seasons.isin(train_seasons).to_numpy())
    rows = frame[frame["in_population"].astype(bool)
                 & ~frame["is_goalkeeper"].astype(bool)
                 & (frame["season"] == season)].reset_index(drop=True)
    if rows.empty or len(train_idx) < 100:
        return None

    X_pred = design.prediction_matrix(d, rows)
    tr, pr = design.prepare_tree(d.X.iloc[train_idx], X_pred, d.categorical)
    fitted = zoo.fit_tree(tr, d.y.iloc[train_idx], pr,
                          d.seasons.to_numpy()[train_idx], d.task, seed)
    if fitted is None:
        return None

    model = _refit_for_contributions(tr, d.y.iloc[train_idx],
                                     fitted.chosen_params, seed)
    contributions = model.predict(pr, pred_contrib=True)
    return {
        "season": int(season),
        "player_ids": rows["player_id"].tolist(),
        "feature_names": list(pr.columns),
        # Last column is the expected value; SHAP + base == prediction exactly.
        "shap": contributions[:, :-1],
        "base_value": float(contributions[0, -1]),
        "predictions": fitted.predictions,
    }


def _refit_for_contributions(X, y, params: dict, seed: int):
    """The same LightGBM configuration `zoo` chose, refitted to expose contribs.

    `zoo.fit_tree` returns predictions rather than the estimator, and widening
    its return type to serve one consumer would change a module every phase
    depends on. Refitting with the parameters it selected is the smaller change,
    and a test asserts the two produce identical predictions.
    """
    import lightgbm as lgb

    model = lgb.LGBMRegressor(
        objective="regression", n_estimators=zoo.LGB_ESTIMATORS,
        learning_rate=zoo.LGB_LEARNING_RATE,
        num_leaves=params.get("num_leaves", zoo.LGB_LEAVES[0]),
        min_child_samples=zoo.LGB_MIN_CHILD, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1)
    return model.fit(X, y)


def explain_player(block: dict, player_id: str, top_n: int = 4) -> dict:
    """One player's explanation, grouped by feature family, in §28's wording."""
    try:
        index = block["player_ids"].index(player_id)
    except ValueError:
        return {"available": False, "reason": "player not scored in this season"}

    values = np.asarray(block["shap"][index], dtype=float)
    by_group: dict[str, float] = {}
    by_feature: list[dict] = []
    for name, value in zip(block["feature_names"], values):
        # One-hot and missingness columns carry the base feature's name.
        base = name.split("__")[0].rsplit("_", 1)[0] if "__" in name else name
        group = _group_of(name) if _group_of(name) != "other" else _group_of(base)
        by_group[group] = by_group.get(group, 0.0) + float(value)
        by_feature.append({"feature": name, "contribution": round(float(value), 4),
                           "group": group})

    ordered = sorted(by_group.items(), key=lambda kv: -kv[1])
    positives = [(g, v) for g, v in ordered if v > 0][:top_n]
    negatives = [(g, v) for g, v in ordered[::-1] if v < 0][:top_n]

    return {
        "available": True,
        "base_value": round(block["base_value"], 4),
        "prediction": round(float(block["predictions"][index]), 4),
        "why_the_model_likes_him": [
            {"factor": GROUP_LABELS.get(g, g),
             "contribution": round(v, 4),
             "statement": POSITIVE.format(label=GROUP_LABELS.get(g, g))}
            for g, v in positives],
        "what_counts_against_him": [
            {"factor": GROUP_LABELS.get(g, g),
             "contribution": round(v, 4),
             "statement": NEGATIVE.format(label=GROUP_LABELS.get(g, g))}
            for g, v in negatives],
        "top_features": sorted(by_feature, key=lambda r: -abs(r["contribution"]))[:10],
        "attribution_caveat": (
            "Contributions are grouped by feature family because this matrix "
            "carries correlated columns -- §19 measured variance inflation "
            "severe enough that a single feature's share is not separable from "
            "its neighbours'. Read the family, not the column. And these are "
            "associations within a fitted model, not causes: the model "
            "associates these factors with a higher or lower prediction, which "
            "is not a claim that changing them would change his value."),
    }
