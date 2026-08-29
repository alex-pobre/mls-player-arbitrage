"""Target variables for both tracks — the things Phase 5 is asked to predict.

Brief section 17 refuses to let one target carry the project, and DISCOVERY
section 9.3 says why that refusal is well founded here: the target the brief
most obviously wants (market value) has the worst coverage, the fewest cohorts
and a known survivorship problem, while the target with near-complete coverage
(compensation) measures cost rather than resale value. So both are built, and
brief section 32's agreement question becomes answerable rather than rhetorical.

What is built
-------------

===================================== ============================================
Track 1 — compensation (backbone)     Track 2 — market value (headline)
===================================== ============================================
``target_log_comp_t2`` / ``_t3``      ``target_log_mv_t2`` / ``_t3``
``target_comp_doubled_t2`` / ``_t3``  ``target_mv_doubled_t2`` / ``_t3``
                                      ``target_any_fee_transfer_t2`` / ``_t3``
                                      ``target_significant_transfer_t2`` / ``_t3``
                                      ``target_max_transfer_fee_eur_t2`` / ``_t3``
===================================== ============================================

Rules
-----

**A target is null when it was not observed, and is never imputed.** A player
who leaves MLS loses compensation coverage; a player Transfermarkt stops
tracking loses valuation coverage. Both are outcomes, and the panel already
carries ``*_target_observable_*`` flags so Phase 5 can model the missingness
instead of silently conditioning on it (brief sections 12 and 46).

**A target is only built where its horizon has been reached.** ``horizon_reached_t3``
is false for the recent cohorts; a null there means "not yet", not "did not
happen", and conflating the two would score the model against a future that has
not occurred.

**Doubling is measured in the same currency at both ends.** The growth target
compares the value at T+k against the value AT THE PREDICTION DATE, which is the
feature the model is given. Comparing against the season-T value instead would
make the target partly a function of a staleness the model cannot see.

**Transfer targets count only events that certainly fall inside the window.**
An event whose plausible interval straddles either edge is excluded and counted,
using the same interval machinery as the feature side (:mod:`src.features.pit`).
A transfer that may or may not have happened by T+2 cannot be a label for T+2.

**No transfer record means no transfer, not no observation.** A player matched to
Transfermarkt who has no rows in the transfers table did not move, and his label
is ``False``. The distinction matters more than it looks: making it ``NULL``
instead defines the target only over players who transferred at some point,
which conditions the label on the outcome. It is the one assumption in this
module that could be wrong in a way the data cannot check -- if the
redistribution simply omits some moves, those become false negatives -- and it
is preferred to the alternative because the alternative is a selection effect
rather than a measurement error.

**A zero fee is censored, not free.** Transfermarkt records an undisclosed fee
as 0, so ``target_any_fee_transfer`` and ``target_significant_transfer`` are
different questions and are kept apart. The fee magnitude is carried separately
and is meaningful only conditional on a sale — the hurdle structure of brief
section 18.

Usage: imported by :mod:`src.features.build_model_frame`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features.pit import KNOWN, annotate_transfers
from src.utils.config import Config
from src.utils.logging import get_logger

log = get_logger(__name__)

# Target-side valuation tolerance, mirroring `panel.TARGET_TOLERANCE_DAYS`.
TARGET_TOLERANCE_DAYS = 365


def _settings(cfg: Config) -> tuple[tuple[int, ...], float, float]:
    """Horizons, breakout multiple and transfer threshold, from config.

    Read rather than hard-coded because the transfer threshold in particular is
    an OUTPUT of `src.features.target_power`, and a constant here would let the
    two disagree without anything noticing.
    """
    t = cfg.require("targets")
    return (tuple(int(h) for h in t["horizons"]),
            float(t["breakout_multiple"]),
            float(t["significant_transfer_threshold_eur"]))


def _log1p(values: pd.Series) -> pd.Series:
    v = pd.to_numeric(values, errors="coerce")
    return np.log1p(v.where(v >= 0))


# --------------------------------------------------------------------------
# Track 1 -- compensation
# --------------------------------------------------------------------------

def compensation_targets(cfg: Config, panel: pd.DataFrame, interim: Path,
                         horizons: tuple[int, ...], breakout: float) -> pd.DataFrame:
    """Guaranteed compensation for season T+k, and whether it doubled.

    Taken from the MLSPA release for season T+k itself, not from an as-of join:
    a target is allowed to be a future observation, which is exactly what
    separates it from a feature. The value used is the LAST release for that
    season, because mid-season releases revise upward as signings land and the
    final one is the season's settled figure.
    """
    sal = pd.read_parquet(interim / "asa_player_salaries.parquet")
    latest = (sal.sort_values("mlspa_release")
                 .groupby(["player_id", "season"])
                 .agg(comp=("guaranteed_compensation", "last"),
                      released=("mlspa_release", "last")))

    out = panel[["player_id", "season"]].copy()
    base = pd.to_numeric(panel["guaranteed_compensation"], errors="coerce")

    for k in horizons:
        idx = pd.MultiIndex.from_arrays([panel["player_id"], panel["season"] + k])
        future = pd.Series(latest["comp"].reindex(idx).to_numpy(), index=panel.index)
        reached = panel[f"horizon_reached_t{k}"].astype(bool)
        future = future.where(reached)

        out[f"target_log_comp_t{k}"] = _log1p(future)
        out[f"target_comp_doubled_t{k}"] = (
            (future >= breakout * base)
            .where(future.notna() & base.notna() & (base > 0))
        )
    return out


# --------------------------------------------------------------------------
# Track 2 -- market value
# --------------------------------------------------------------------------

def market_value_targets(cfg: Config, panel: pd.DataFrame, interim: Path,
                         horizons: tuple[int, ...], breakout: float) -> pd.DataFrame:
    """Transfermarkt valuation at the T+k horizon, and whether it doubled.

    The observation used is the first valuation at or after the horizon date and
    within ``TARGET_TOLERANCE_DAYS`` of it — the same rule the panel used to
    decide observability, so the target exists exactly where the panel said it
    could. Without the tolerance, a valuation three years late would stand in
    for a missing one and turn a coverage failure into a quiet success.
    """
    out = panel[["player_id", "season"]].copy()
    cols = [f"target_log_mv_t{k}" for k in horizons] + \
           [f"target_mv_doubled_t{k}" for k in horizons]
    if not cfg.overlay_enabled:
        for c in cols:
            out[c] = pd.NA
        return out

    pv = pd.read_parquet(interim / "tm_player_valuations.parquet")
    by_player = {pid: (g["date"].to_numpy(), g["market_value_in_eur"].to_numpy())
                 for pid, g in pv.sort_values("date").groupby("player_id")}
    tol = np.timedelta64(TARGET_TOLERANCE_DAYS, "D")
    base = pd.to_numeric(panel["market_value_eur"], errors="coerce")

    for k in horizons:
        horizon = (panel["prediction_date"] + pd.DateOffset(years=k)).to_numpy()
        reached = panel[f"horizon_reached_t{k}"].astype(bool).to_numpy()
        values = np.full(len(panel), np.nan)
        for i, (tm_id, hd, ok) in enumerate(zip(panel["tm_player_id"], horizon, reached)):
            if not ok or pd.isna(tm_id):
                continue
            entry = by_player.get(tm_id)
            if entry is None:
                continue
            dates, vals = entry
            after = np.searchsorted(dates, hd, side="left")
            if after < len(dates) and (dates[after] - hd) <= tol:
                values[i] = vals[after]
        future = pd.Series(values, index=panel.index)
        out[f"target_log_mv_t{k}"] = _log1p(future)
        out[f"target_mv_doubled_t{k}"] = (
            (future >= breakout * base)
            .where(future.notna() & base.notna() & (base > 0))
        )
    return out


# --------------------------------------------------------------------------
# Track 2 -- transfer outcomes
# --------------------------------------------------------------------------

def transfer_targets(cfg: Config, panel: pd.DataFrame, interim: Path,
                     horizons: tuple[int, ...], threshold_eur: float) -> pd.DataFrame:
    """Outbound moves in the (P, P+k] window, split by fee.

    Three distinct questions, which brief section 17 insists are not one:

    * ``target_any_fee_transfer_t{k}`` — did a fee-bearing move happen at all?
    * ``target_significant_transfer_t{k}`` — did one at or above the threshold?
    * ``target_max_transfer_fee_eur_t{k}`` — how large was the largest, given one
      happened. Null when none did, because a fee of zero and no transfer are
      different states and averaging them together would model neither.

    Only events whose interval lies wholly inside the window count. An event
    that may straddle either edge is excluded and counted in
    ``transfer_target_ambiguous_t{k}`` so the exclusion is visible.
    """
    out = panel[["player_id", "season"]].copy()
    names = ["target_any_fee_transfer_t{}", "target_significant_transfer_t{}",
             "target_max_transfer_fee_eur_t{}", "transfer_target_ambiguous_t{}"]
    if not cfg.overlay_enabled:
        for k in horizons:
            for n in names:
                out[n.format(k)] = pd.NA
        return out

    tr = annotate_transfers(cfg, pd.read_parquet(interim / "tm_transfers.parquet"))
    tr = tr[tr["player_id"].isin(set(panel["tm_player_id"].dropna()))]
    by_player = {pid: g for pid, g in tr.groupby("player_id")}

    for k in horizons:
        horizon = panel["prediction_date"] + pd.DateOffset(years=k)
        reached = panel[f"horizon_reached_t{k}"].astype(bool)
        any_fee, significant, max_fee, ambiguous = [], [], [], []

        empty = tr.iloc[:0]
        for tm_id, P, H, ok in zip(panel["tm_player_id"], panel["prediction_date"],
                                   horizon, reached):
            if not ok or pd.isna(tm_id):
                # No horizon, or no Transfermarkt record: the outcome is not
                # observable and the label does not exist.
                any_fee.append(pd.NA); significant.append(pd.NA)
                max_fee.append(np.nan); ambiguous.append(pd.NA)
                continue
            # A MATCHED player with no transfer rows is a player who did not
            # transfer, and his label is False. Treating him as unobserved --
            # which this did until the Phase 4 gate review -- defines the target
            # only for players who moved at some point in their career, which is
            # conditioning the label on the outcome. It dropped 1,012 of 2,732
            # matched rows (37%), concentrated on exactly the group least likely
            # to be sold abroad, and inflated every positive rate accordingly.
            g = by_player.get(tm_id, empty)
            # Wholly inside (P, H]: certainly after the prediction date and
            # certainly complete by the horizon.
            inside = (g["event_earliest"] > P) & (g["event_latest"] <= H)
            # Overlaps the window without being contained by it.
            straddles = ~inside & (g["event_latest"] > P) & (g["event_earliest"] <= H)

            fees = pd.to_numeric(g.loc[inside, "transfer_fee"], errors="coerce")
            paid = fees[fees > 0]
            any_fee.append(bool(len(paid) > 0))
            significant.append(bool((paid >= threshold_eur).any()))
            max_fee.append(float(paid.max()) if len(paid) else np.nan)
            ambiguous.append(int(straddles.sum()))

        out[f"target_any_fee_transfer_t{k}"] = pd.array(any_fee, dtype="boolean")
        out[f"target_significant_transfer_t{k}"] = pd.array(significant, dtype="boolean")
        out[f"target_max_transfer_fee_eur_t{k}"] = max_fee
        out[f"transfer_target_ambiguous_t{k}"] = pd.array(ambiguous, dtype="Int64")
    return out


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------

def build(cfg: Config, panel: pd.DataFrame,
          interim: Path) -> tuple[pd.DataFrame, dict]:
    """Both tracks, keyed on (player_id, season), plus a coverage summary."""
    horizons, breakout, threshold_eur = _settings(cfg)
    parts = [
        compensation_targets(cfg, panel, interim, horizons, breakout),
        market_value_targets(cfg, panel, interim, horizons, breakout),
        transfer_targets(cfg, panel, interim, horizons, threshold_eur),
    ]
    out = parts[0]
    for part in parts[1:]:
        out = out.merge(part, on=["player_id", "season"], how="left")

    # Coverage is reported against the rows where the horizon has actually
    # arrived. Pooling those with the recent cohorts would mix "not yet" into
    # "did not happen", which is exactly the confusion the horizon flags exist
    # to prevent -- and it would make Track 1 look half-covered when its real
    # gap is players who left the league.
    pop = panel["in_population"].to_numpy()
    summary: dict = {
        "horizons": list(horizons),
        "breakout_multiple": breakout,
        "significant_transfer_threshold_eur": threshold_eur,
        "significant_transfer_power_verdict": cfg.require(
            "targets", "significant_transfer_power_verdict"),
        "primary_transfer_target": cfg.require("targets", "primary_transfer_target"),
        "by_target": {},
    }
    for col in out.columns:
        if not (col.startswith("target_") or col.startswith("transfer_target_")):
            continue
        k = int(col[-1])
        reached = panel[f"horizon_reached_t{k}"].astype(bool).to_numpy() & pop
        series = out.loc[reached, col]
        observed = series.notna()
        entry = {
            "horizon": k,
            "population_rows": int(pop.sum()),
            "horizon_reached_rows": int(reached.sum()),
            "observed": int(observed.sum()),
            "coverage_where_horizon_reached": (
                round(float(observed.mean()), 4) if reached.sum() else None),
            "unobserved_despite_horizon": int((~observed).sum()),
        }
        values = series.dropna()
        if len(values) and (str(series.dtype) == "boolean"
                            or set(values.unique()) <= {True, False}):
            positives = int(values.astype("boolean").fillna(False).sum())
            entry["positives"] = positives
            entry["positive_rate"] = round(positives / len(values), 4)
        summary["by_target"][col] = entry

    log.info("targets: %d columns", len(summary["by_target"]))
    for col, e in summary["by_target"].items():
        rate = "" if "positive_rate" not in e else \
            f", {e['positives']} positive ({100 * e['positive_rate']:.1f}%)"
        log.info("    %-38s %5.1f%% of %d rows whose T+%d horizon has arrived%s",
                 col, 100 * (e["coverage_where_horizon_reached"] or 0),
                 e["horizon_reached_rows"], e["horizon"], rate)
    return out, summary
