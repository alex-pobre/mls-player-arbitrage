"""The design matrix: which columns a model may see, and how they are prepared.

The registry already answers the leakage question — a column carries
``safe_for_model`` or it does not, and 106 of them do. This module answers the
second question, which is different and is not about leakage at all: **of the
columns a model *may* see, which should it?**

Three exclusions, all for modelling reasons rather than dating ones
------------------------------------------------------------------

``team_id`` and ``nationality`` are safe to know at the prediction date and are
still kept out of the default matrix. A 30-level club identifier lets a model
learn "Atlanta players get sold" rather than "players like this get sold", and
a 112-level nationality field lets it learn a passport. Both would fit
identity where the project is trying to fit characteristics, and both are
already represented by things that transfer: the club through
``team_points_per_game`` and the rest of the team-context block, the player
through his own performance. They stay available behind a flag so the claim can
be tested rather than asserted.

``primary_broad_position`` and ``primary_general_position`` are career-level
summaries computed over a player's whole ASA history, including seasons after
T. ``general_position`` is the season-T value and is the one used. The
career-level pair is not a leak in the strict sense — a position rarely changes
— but "rarely" is not "never", and the season-specific field is strictly better
information anyway.

Preparation
-----------

**Imputation is fitted on the training fold only**, inside a scikit-learn
pipeline, so a test fold's own distribution never informs how its gaps are
filled. This is the ordinary discipline; it is stated because the panel has
structural missingness — a player's first season has no trajectory features at
all — and a median computed over the full panel would quietly encode the future.

**Missingness gets its own indicator columns.** A null here usually means
something: no previous season, no Transfermarkt match, a pooled multi-club
season. Filling those with a median and saying nothing throws away the more
informative half of the signal.

**Gradient-boosted models receive the raw columns with their nulls intact.**
LightGBM learns a split direction for missing values, which is strictly more
expressive than an imputed median, and imputing first would discard that.

Usage: imported by :mod:`src.models.train`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.features.registry import ALL_ENTRIES
from src.utils.logging import get_logger

log = get_logger(__name__)

# Safe to know, deliberately not modelled. Each entry is a modelling judgement,
# not a leakage verdict -- the leakage verdicts live in the registry.
EXCLUDED_FROM_DESIGN: dict[str, str] = {
    "team_id": "30-level club identity. Lets a model learn 'Atlanta players get "
               "sold' instead of 'players like this get sold'. The club's "
               "effect is already carried by the team-context block, in a form "
               "that transfers to a club the model has not seen.",
    "nationality": "112 levels, and a passport is not a player characteristic. "
                   "Would also be nearly a fixed effect for the 38% of the "
                   "population who are American.",
    "primary_broad_position": "Career-level summary computed over the player's "
                              "whole ASA history, including seasons after T. "
                              "`general_position` is the season-T value and is "
                              "used instead.",
    "primary_general_position": "Career-level summary over the whole ASA history, "
                                "including seasons after T. Superseded by `general_position`, "
                                "which is the season-T value and is strictly better information.",
    "season": "Fold key. A model given the season number will extrapolate a "
              "time trend it cannot validate.",
    "first_observed_mls_season": "A season number in disguise, and correlated "
                                 "with the fold index. `seasons_observed_to_date` "
                                 "carries the same information relative to T.",
}

# Low-cardinality categoricals that ARE modelled, one-hot encoded.
CATEGORICAL = ("general_position",)


@dataclass
class Design:
    """A prepared modelling problem: rows, columns, target, and what was dropped."""

    X: pd.DataFrame
    y: pd.Series
    seasons: pd.Series
    player_ids: pd.Series
    target: str
    horizon: int
    task: str                      # "regression" | "classification"
    numeric: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    excluded: dict[str, str] = field(default_factory=dict)
    # The source rows behind `X`, in the same order. Set by the caller, because
    # the baselines need monetary columns the design deliberately dropped and
    # re-deriving the row selection in two places is how they drift apart.
    frame_view: pd.DataFrame | None = None

    def __len__(self) -> int:
        return len(self.X)

    def summary(self) -> dict:
        return {
            "target": self.target,
            "horizon": self.horizon,
            "task": self.task,
            "rows": int(len(self.X)),
            "columns": int(self.X.shape[1]),
            "numeric_columns": len(self.numeric),
            "categorical_columns": len(self.categorical),
            "seasons": sorted(int(s) for s in self.seasons.unique()),
            "positive_rate": (round(float(self.y.mean()), 4)
                              if self.task == "classification" else None),
        }


def eligible_columns(frame: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    """Registry-safe columns, less the ones excluded for modelling reasons."""
    safe = [e.name for e in ALL_ENTRIES
            if e.safe_for_model and e.name in frame.columns]
    kept = [c for c in safe if c not in EXCLUDED_FROM_DESIGN]
    dropped = {c: EXCLUDED_FROM_DESIGN[c] for c in safe if c in EXCLUDED_FROM_DESIGN}
    return kept, dropped


def build(frame: pd.DataFrame, target: str, *,
          goalkeepers: str = "exclude") -> Design:
    """Assemble the modelling problem for one target.

    ``goalkeepers``: ``"exclude"`` (the default) drops keeper rows, because the
    outfield feature set is null for all of them and a pooled model would be
    fitting a column of missing values. ``"only"`` keeps just keepers, for the
    separate goalkeeper model brief section 13 requires. ``"all"`` keeps both and
    exists so that choice can be shown to matter rather than assumed to.
    """
    horizon = int(target[-1])
    task = ("classification" if frame[target].dropna().isin([True, False]).all()
            else "regression")

    rows = frame[frame["in_population"]
                 & frame[f"horizon_reached_t{horizon}"].astype(bool)
                 & frame[target].notna()].copy()

    is_gk = rows["is_goalkeeper"].astype(bool)
    if goalkeepers == "exclude":
        rows = rows[~is_gk]
    elif goalkeepers == "only":
        rows = rows[is_gk]

    kept, dropped = eligible_columns(frame)
    categorical = [c for c in CATEGORICAL if c in kept]
    numeric = [c for c in kept if c not in categorical]

    # A column that is null for every row in scope carries nothing. This is the
    # normal state of the goalkeeper block in an outfield model and vice versa,
    # so it is expected rather than alarming -- but it is logged, because a
    # column that is unexpectedly all-null is a build error.
    all_null = [c for c in numeric if rows[c].isna().all()]
    if all_null:
        log.info("%d columns are null for every row in scope and are dropped "
                 "(expected for the opposite position group): %s...",
                 len(all_null), all_null[:3])
        numeric = [c for c in numeric if c not in all_null]

    # Constant columns cannot inform a model and break some scalers.
    constant = [c for c in numeric if rows[c].nunique(dropna=True) <= 1]
    if constant:
        log.info("dropping %d constant columns: %s", len(constant), constant)
        numeric = [c for c in numeric if c not in constant]

    # Everything numeric becomes float64 with real NaNs. The model frame uses
    # pandas' nullable `boolean` and `Int64` in places, and those propagate a
    # pd.NA that scikit-learn cannot see and pandas will not let a float fill --
    # so the conversion happens once, here, rather than failing three layers in.
    X = rows[numeric + categorical].copy()
    for c in numeric:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype("float64")
    for c in categorical:
        X[c] = X[c].astype("object").where(X[c].notna(), None)

    y = rows[target]
    if task == "classification":
        y = y.astype(bool).astype(int)
    else:
        y = pd.to_numeric(y, errors="coerce")

    design = Design(
        X=X.reset_index(drop=True),
        y=y.reset_index(drop=True),
        seasons=rows["season"].reset_index(drop=True),
        player_ids=rows["player_id"].reset_index(drop=True),
        target=target, horizon=horizon, task=task,
        numeric=numeric, categorical=categorical,
        excluded={**dropped,
                  **{c: "all-null in scope" for c in all_null},
                  **{c: "constant in scope" for c in constant}},
    )
    log.info("design for %s: %d rows x %d columns (%d numeric, %d categorical), "
             "goalkeepers=%s", target, len(design), design.X.shape[1],
             len(numeric), len(categorical), goalkeepers)
    return design


def missingness_indicators(X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """One indicator per column that is ever missing.

    A null in this panel usually means something — no previous season, no
    Transfermarkt match, a pooled multi-club season — so the fact of the gap is
    carried alongside whatever fills it.
    """
    ever_missing = [c for c in columns if X[c].isna().any()]
    return pd.DataFrame(
        {f"{c}__missing": X[c].isna().astype(float) for c in ever_missing},
        index=X.index,
    )


def align_columns(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give both frames the same columns in the same order.

    One-hot encoding a categorical inside a fold can produce a level in training
    that the test fold does not contain, or the reverse. Silently misaligned
    columns are a class of bug that produces plausible numbers.
    """
    columns = sorted(set(train.columns) | set(test.columns))
    return (train.reindex(columns=columns, fill_value=0.0),
            test.reindex(columns=columns, fill_value=0.0))


def one_hot(frame: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    if not categorical:
        return frame.copy()
    return pd.get_dummies(frame, columns=categorical, dummy_na=True, dtype=float)


def prepare_linear(X_train: pd.DataFrame, X_test: pd.DataFrame,
                   numeric: list[str], categorical: list[str]
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute, indicate and encode for a model that cannot take nulls.

    The median is computed on the TRAINING fold only. Computing it over the full
    panel would let a test fold's own distribution decide how its gaps are
    filled, which is a small leak that is easy to introduce and hard to see.
    """
    tr_ind = missingness_indicators(X_train, numeric)
    te_ind = missingness_indicators(X_test, numeric).reindex(
        columns=tr_ind.columns, fill_value=0.0)

    medians = X_train[numeric].median()
    tr = X_train.copy()
    te = X_test.copy()
    tr[numeric] = tr[numeric].fillna(medians)
    te[numeric] = te[numeric].fillna(medians)
    # A column that is entirely null in training has no median; zero is as
    # defensible as anything and the indicator carries the real information.
    tr[numeric] = tr[numeric].fillna(0.0)
    te[numeric] = te[numeric].fillna(0.0)

    tr = pd.concat([one_hot(tr, categorical), tr_ind], axis=1)
    te = pd.concat([one_hot(te, categorical), te_ind], axis=1)
    return align_columns(tr, te)


def prepare_tree(X_train: pd.DataFrame, X_test: pd.DataFrame,
                 categorical: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Encode categoricals, leave nulls alone.

    LightGBM learns a split direction for missing values, which is strictly more
    expressive than an imputed median. Imputing first would throw that away and
    then congratulate the model on handling missing data.
    """
    return align_columns(one_hot(X_train, categorical), one_hot(X_test, categorical))
