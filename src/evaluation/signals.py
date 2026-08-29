"""Phase 6b, Part A — three further §31 signals. **Post-hoc throughout.**

METHODOLOGY §19 governs this module and the first thing it says is the important
one: nothing here re-specifies §17, replaces a Phase 6 verdict, or carries the
gate. These signals are reported *alongside* the pre-registered result.

Why three more, and why these three
-----------------------------------

Brief §31 lists several candidate signals. Phase 6 tested essentially one —
residuals of a price against performance — and found it weak, direction-ambiguous
and substantially age. That is a finding about *residuals*, not about §31, and
the honest response is to try the other kinds before concluding anything about
the question.

The three are chosen to be conceptually distinct from a residual rather than
variants of it:

**Trajectory** measures the *direction* of change in production across
consecutive seasons. A residual measures quality against a price; the target is
future appreciation, and improvement is different information from quality. A
good player who is not improving and an ordinary player who is improving score
the same on a residual and differently here.

**Age-curve deviation** measures production against a position-specific ageing
curve, per brief §14. Phase 6 found two-thirds of the compensation residual's
increment was age, and treated age as a nuisance to control away. This treats it
as structure worth using: a 22-year-old and a 30-year-old producing the same
`ga_total_p90` are not the same observation, and the curve is what says so.

**Playing-time growth** measures change in minutes and in share of available
minutes. A club giving a player more of the season is expressing an opinion, and
it expresses it before the market reprices him — which is the only sense in which
anything here could be early.

What is fitted, and on what
---------------------------

**The ageing curve is fitted on the training seasons only, per fold.** It is a
quadratic in age per position — deliberately the least flexible thing that can be
called a curve, because §19.4 forbids expanding the model class and choosing a
spline's flexibility from the results is that same mistake one level down.

**The two composites need no fitting.** They are within-season percentile ranks
of columns already observed at the prediction date, averaged. Ranks rather than
z-scores so that no component dominates on units or tail length, and within
season so that a league-wide shift in production does not become a trend.

The coverage cost, stated up front
----------------------------------

Every delta column is null in a player's **first observed season** — there is no
previous season to difference against. That is 28% of the population, and it is
not a random 28%: it is the newest arrivals and the youngest players, which is
much of the group a recruitment tool exists to find. Both composites inherit
that gap. It is reported per signal rather than absorbed, and it is a genuine
limitation of trajectory as a signal class on this data, not an implementation
detail.

Usage: imported by :mod:`src.evaluation.oos`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import Config
from src.utils.logging import get_logger

log = get_logger(__name__)

# The signal columns this module adds to the out-of-sample panel.
SIGNAL_COLUMNS = ("trajectory_signal", "playing_time_growth", "age_curve_deviation")


def _rank_composite(rows: pd.DataFrame, components: list[str]) -> pd.Series:
    """Mean of within-season percentile ranks, over the components present.

    A row missing *any* component is left null rather than scored on the ones it
    has. Averaging over a varying number of components would put two players on
    two different scales in one ranking — the same rule the Opportunity Score
    follows, for the same reason.
    """
    present = [c for c in components if c in rows.columns]
    if not present:
        return pd.Series(np.nan, index=rows.index)
    ranks = pd.DataFrame(
        {c: pd.to_numeric(rows[c], errors="coerce").rank(pct=True) for c in present},
        index=rows.index)
    complete = ranks.notna().all(axis=1)
    return ranks.mean(axis=1).where(complete)


def age_curve_deviation(cfg: Config, train: pd.DataFrame,
                        predict: pd.DataFrame) -> pd.Series:
    """Production minus what a position's ageing curve expects at that age.

    Brief §14. One quadratic per position, fitted on the training seasons only,
    evaluated on the prediction rows. A position with too few training rows gets
    no curve and its players get no signal — an honest null rather than a curve
    fitted through nine points and a hope.

    Returns positive where a player produces *above* the curve for his age and
    position.
    """
    spec = cfg.require("evaluation", "exploration", "signals", "age_curve")
    response, degree = spec["response"], int(spec["degree"])
    floor = int(spec["min_rows_per_position"])

    out = pd.Series(np.nan, index=predict.index, dtype=float)
    if response not in train.columns:
        return out

    for position, block in train.groupby("general_position"):
        age = pd.to_numeric(block["age_at_league_year_end"], errors="coerce")
        y = pd.to_numeric(block[response], errors="coerce")
        ok = age.notna() & y.notna()
        if ok.sum() < floor:
            log.info("age curve: %s has %d training rows, below the %d floor "
                     "-- no curve fitted and its players get no signal",
                     position, int(ok.sum()), floor)
            continue
        coefficients = np.polyfit(age[ok], y[ok], degree)

        target = predict["general_position"] == position
        p_age = pd.to_numeric(predict.loc[target, "age_at_league_year_end"],
                              errors="coerce")
        p_y = pd.to_numeric(predict.loc[target, response], errors="coerce")
        expected = np.polyval(coefficients, p_age)
        out.loc[target] = (p_y - expected).astype(float)
    return out


def add_signals(cfg: Config, train: pd.DataFrame,
                predict: pd.DataFrame) -> dict[str, pd.Series]:
    """Every Part A signal for one fold's prediction rows.

    ``train`` is the training seasons, ``predict`` the season being scored.
    Only the ageing curve uses ``train`` — the composites are cross-sectional
    transformations of columns already knowable at the prediction date, which is
    why they need no fitting and cannot leak.
    """
    signals = cfg.require("evaluation", "exploration", "signals")
    out = {
        "trajectory_signal": _rank_composite(
            predict, list(signals["trajectory"]["components"])),
        "playing_time_growth": _rank_composite(
            predict, list(signals["playing_time_growth"]["components"])),
        "age_curve_deviation": age_curve_deviation(cfg, train, predict),
    }
    return {k: v.reset_index(drop=True) for k, v in out.items()}


def coverage_note(panel: pd.DataFrame) -> dict:
    """How much of the population each signal can score, and who it misses.

    The composites are null for a player's first observed season, which is 28%
    of the population and is emphatically not a random 28% — it is the newest
    and youngest players. A signal that cannot see them is a signal with a hole
    where a recruitment tool most needs to look, and that is a property of the
    signal class rather than of this implementation.
    """
    rows = []
    for name in SIGNAL_COLUMNS:
        if name not in panel.columns:
            continue
        present = panel[name].notna()
        entry = {"signal": name,
                 "coverage": round(float(present.mean()), 4),
                 "n_scored": int(present.sum()),
                 "n_missing": int((~present).sum())}
        for column, label in (("age_at_league_year_end", "age"),
                              ("guaranteed_compensation", "compensation"),
                              ("seasons_observed_to_date", "seasons_observed")):
            if column not in panel.columns:
                continue
            values = pd.to_numeric(panel[column], errors="coerce")
            if present.any() and (~present).any():
                entry[f"mean_{label}_scored"] = round(float(values[present].mean()), 2)
                entry[f"mean_{label}_missing"] = round(float(values[~present].mean()), 2)
        if "is_first_observed_season" in panel.columns:
            first = panel["is_first_observed_season"].astype("boolean").fillna(False)
            entry["share_of_missing_that_is_a_first_season"] = (
                round(float(first[~present].mean()), 4) if (~present).any() else None)
        rows.append(entry)
    return {"by_signal": rows,
            "note": ("Both composites difference against a previous season, so "
                     "they are null in a player's first observed one. That gap "
                     "is the newest and youngest players -- much of the group a "
                     "recruitment tool exists to find.")}
