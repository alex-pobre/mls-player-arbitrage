"""Validate the 1-February-of-T+1 prediction-date convention against the data.

Phase 1 *proposed* this convention and recorded it as an untested assumption.
This module tests it, per season, against four independent calendars:

1. **MLSPA compensation releases** -- observed in the ASA salary table. The
   convention requires the final release for season T to precede 1 Feb T+1.
2. **Transfermarkt valuation batches** -- observed in the valuations table. The
   convention is only useful if a recent batch precedes the prediction date;
   staleness is measured rather than assumed.
3. **The MLS Primary Transfer Window** -- reference data in configuration
   (``prediction.mls_transfer_windows``). The convention is defensible as a
   *recruitment* decision point only if 1 February sits at or before the moment
   a club can still act.
4. **Transfer records with window-boundary dating** -- 19.7% of Transfermarkt
   transfers are rounded to ``01-01`` / ``06-30`` / ``12-31``. This quantifies
   how many MLS-involved events are decidable at each prediction date and how
   many are genuinely ambiguous.

The convention is not assumed to hold uniformly. Where a season deviates, the
deviation is reported with the number attached and a per-season handling rule,
rather than averaged away.

Usage:
    python -m src.features.validate_prediction_date
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd

from src.features.pit import (
    AMBIGUOUS, FUTURE, KNOWN,
    WindowCalendar, annotate_transfers, classify_against_date, prediction_date,
)
from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

# A valuation older than this at the prediction date is reported separately:
# it is a carry-forward from a previous annual cycle rather than a current read
# of the player, which is a materially different feature.
STALE_VALUATION_DAYS = 365


def _feature_seasons(cfg: Config) -> list[int]:
    """Seasons usable as feature years: complete, and within the panel window."""
    first = int(cfg.require("seasons", "panel_first"))
    last = int(cfg.require("seasons", "panel_last"))
    completed = set(cfg.completed_seasons)
    return [s for s in range(first, last + 1) if s in completed]


# --------------------------------------------------------------------------
# calendar 1 -- MLSPA releases
# --------------------------------------------------------------------------

def check_mlspa_releases(cfg: Config, interim: Path) -> list[dict]:
    sal = pd.read_parquet(interim / "asa_player_salaries.parquet")
    rows = []
    for T in _feature_seasons(cfg):
        P = prediction_date(cfg, T)
        rel = sorted(pd.to_datetime(
            sal.loc[sal["season"] == T, "mlspa_release"].dropna().unique()))
        if not rel:
            rows.append({"season": T, "prediction_date": str(P.date()),
                         "n_releases": 0, "last_release": None,
                         "days_before_prediction": None, "holds": False,
                         "note": "no MLSPA release observed for this season"})
            continue
        last = pd.Timestamp(rel[-1])
        rows.append({
            "season": T,
            "prediction_date": str(P.date()),
            "n_releases": len(rel),
            "releases": [str(pd.Timestamp(d).date()) for d in rel],
            "last_release": str(last.date()),
            "days_before_prediction": int((P - last).days),
            "holds": bool(last <= P),
            "note": ("single release, published post-season -- no in-season "
                     "compensation observation exists for this year"
                     if len(rel) == 1 else ""),
        })
    return rows


# --------------------------------------------------------------------------
# calendar 2 -- Transfermarkt valuation batches
# --------------------------------------------------------------------------

def check_valuation_batches(cfg: Config, interim: Path, processed: Path) -> list[dict]:
    if not cfg.overlay_enabled:
        return []

    pv = pd.read_parquet(interim / "tm_player_valuations.parquet")
    xg = pd.read_parquet(interim / "asa_player_xgoals.parquet")
    idmap = pd.read_parquet(processed / "player_identity_map.parquet")
    tm = idmap[(idmap["source"] == "transfermarkt") & idmap["source_player_id"].notna()]
    canon_to_tm = tm.set_index("canonical_player_id")["source_player_id"].to_dict()

    min_minutes = int(cfg.require("entity_resolution", "population_min_minutes"))
    rows = []
    for T in _feature_seasons(cfg):
        P = prediction_date(cfg, T)
        pop = set(xg.loc[(xg["season"] == T)
                         & (xg["minutes_played"] >= min_minutes), "player_id"])
        tm_ids = {canon_to_tm[p] for p in pop if p in canon_to_tm}

        avail = pv[pv["player_id"].isin(tm_ids) & (pv["date"] <= P)]
        last = avail.sort_values("date").groupby("player_id").last()
        stale = (P - last["date"]).dt.days

        # The largest single batch on or before P, as the practical "last
        # revaluation cycle" a club would have seen.
        batch_counts = avail.groupby("date")["player_id"].nunique()
        recent = batch_counts[batch_counts.index > P - pd.Timedelta(days=180)]
        biggest = recent.idxmax() if len(recent) else None

        rows.append({
            "season": T,
            "prediction_date": str(P.date()),
            "population": len(pop),
            "matched": len(tm_ids),
            "with_valuation_at_or_before_P": int(len(last)),
            "coverage_of_population": round(len(last) / len(pop), 4) if pop else 0.0,
            "median_staleness_days": int(stale.median()) if len(stale) else None,
            "p90_staleness_days": int(stale.quantile(0.9)) if len(stale) else None,
            "pct_staler_than_365d": (round(100 * float((stale > STALE_VALUATION_DAYS).mean()), 1)
                                     if len(stale) else None),
            "largest_batch_within_180d": str(pd.Timestamp(biggest).date()) if biggest is not None else None,
            "largest_batch_size": int(recent.max()) if len(recent) else 0,
        })
    return rows


# --------------------------------------------------------------------------
# calendar 3 -- MLS Primary Transfer Window
# --------------------------------------------------------------------------

def check_transfer_windows(cfg: Config) -> list[dict]:
    cal = WindowCalendar.from_config(cfg)
    rows = []
    for T in _feature_seasons(cfg) + [max(_feature_seasons(cfg)) + 1]:
        P = prediction_date(cfg, T)
        year = P.year
        opens = cal.open(year, "primary")
        closes = cal.close(year, "primary")
        if opens is None:
            position = "unsourced"
            offset = None
        elif P < opens:
            position = "before window opens"
            offset = int((opens - P).days)
        elif P <= closes:
            position = "inside window"
            offset = -int((P - opens).days)
        else:
            position = "after window closes"
            offset = -int((P - opens).days)
        rows.append({
            "feature_season": T,
            "prediction_date": str(P.date()),
            "window_year": year,
            "primary_open": str(opens.date()) if opens is not None else None,
            "primary_close": str(closes.date()),
            "confidence": cal.confidence(year),
            "prediction_date_position": position,
            "days_from_open": offset,
            # The convention is defensible when a club could still act, i.e.
            # the window had not closed at the prediction date.
            "actionable": bool(P <= closes),
        })
    return rows


# --------------------------------------------------------------------------
# calendar 4 -- window-boundary transfer dating
# --------------------------------------------------------------------------

def check_boundary_dating(cfg: Config, interim: Path) -> dict:
    if not cfg.overlay_enabled:
        return {"skipped": True, "reason": "overlay disabled"}

    tr = pd.read_parquet(interim / "tm_transfers.parquet")
    clubs = pd.read_parquet(interim / "tm_clubs.parquet")
    mls_clubs = set(clubs.loc[
        clubs["domestic_competition_id"] == cfg.require(
            "sources", "transfermarkt", "mls_competition_id"), "club_id"])

    tr = annotate_transfers(cfg, tr)
    panel_first = int(cfg.require("seasons", "panel_first"))
    out = tr[tr["from_club_id"].isin(mls_clubs)
             & (tr["transfer_date"].dt.year >= panel_first)].copy()

    md = out["transfer_date"].dt.strftime("%m-%d")
    by_stamp = {}
    for stamp in sorted(md[out["date_precision"] == "window_boundary"].unique()):
        sel = out[(out["date_precision"] == "window_boundary") & md.eq(stamp)]
        by_stamp[stamp] = {
            "n": int(len(sel)),
            "with_fee": int((sel["transfer_fee"] > 0).sum()),
            "median_interval_days": int(sel["interval_days"].median()),
            "max_interval_days": int(sel["interval_days"].max()),
        }

    # Per prediction date: how do MLS outbound moves classify?
    per_date = []
    for T in _feature_seasons(cfg):
        P = prediction_date(cfg, T)
        status = classify_against_date(out, P)
        counts = status.value_counts().to_dict()
        # The ambiguity that actually matters is the band immediately around
        # the prediction date -- events that could sit on either side of it.
        amb = out[status.eq(AMBIGUOUS)]
        per_date.append({
            "feature_season": T,
            "prediction_date": str(P.date()),
            "known": int(counts.get(KNOWN, 0)),
            "future": int(counts.get(FUTURE, 0)),
            "ambiguous": int(counts.get(AMBIGUOUS, 0)),
            "ambiguous_with_fee": int((amb["transfer_fee"] > 0).sum()),
            "ambiguous_stamps": {str(k): int(v) for k, v in
                                 amb["transfer_date"].dt.strftime("%m-%d")
                                 .value_counts().items()},
        })

    day_rows = out[out["date_precision"] == "day"]
    boundary_rows = out[out["date_precision"] == "window_boundary"]
    return {
        "mls_outbound_total": int(len(out)),
        "day_precision": int(len(day_rows)),
        "window_boundary": int(len(boundary_rows)),
        "boundary_share": round(len(boundary_rows) / len(out), 4) if len(out) else 0.0,
        "fee_rate_day_precision": round(float((day_rows["transfer_fee"] > 0).mean()), 4),
        "fee_rate_boundary": round(float((boundary_rows["transfer_fee"] > 0).mean()), 4),
        "by_stamp": by_stamp,
        "per_prediction_date": per_date,
    }


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def render(cfg: Config, res: dict) -> str:
    L: list[str] = []
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    L += [
        "# Prediction-Date Convention — Validation",
        "",
        f"Generated: {now}",
        f"Snapshot (`as_of_date`): {cfg.as_of_date}",
        f"Convention under test: **prediction date = "
        f"{cfg.require('prediction', 'day')} "
        f"{dt.date(2000, int(cfg.require('prediction', 'month')), 1).strftime('%B')} "
        f"of year T+1**",
        "",
        "Phase 1 proposed this convention and recorded it as an untested "
        "assumption. Everything below is measured from the data or from "
        "individually sourced league reference dates. Regenerate with "
        "`python -m src.features.validate_prediction_date`.",
        "",
        "---",
        "",
        "## 1. MLSPA compensation releases",
        "",
        "The convention requires the final compensation release for season T to "
        "precede 1 February of T+1, so a club could have read it.",
        "",
        "| Season | Releases | Last release | Days before prediction date | Holds |",
        "| --- | ---: | --- | ---: | --- |",
    ]
    for r in res["mlspa"]:
        L.append(f"| {r['season']} | {r['n_releases']} | {r['last_release']} | "
                 f"{r['days_before_prediction']} | {'yes' if r['holds'] else '**NO**'} |")
    anomalies = [r for r in res["mlspa"] if r.get("note")]
    if anomalies:
        L += ["", "Seasons with an atypical release pattern:", ""]
        for r in anomalies:
            L.append(f"- **{r['season']}** — {r['note']} "
                     f"(releases: {', '.join(r['releases'])}).")

    if res.get("valuations"):
        L += [
            "",
            "## 2. Transfermarkt valuation batches",
            "",
            "Coverage and staleness of the last valuation at or before the "
            "prediction date, over each season's ≥500-minute ASA population.",
            "",
            "| Season | Population | Matched | With valuation ≤ P | Coverage | Median staleness (d) | p90 (d) | % >365d | Largest batch ≤180d |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for r in res["valuations"]:
            L.append(
                f"| {r['season']} | {r['population']} | {r['matched']} | "
                f"{r['with_valuation_at_or_before_P']} | "
                f"{100 * r['coverage_of_population']:.1f}% | "
                f"{r['median_staleness_days']} | {r['p90_staleness_days']} | "
                f"{r['pct_staler_than_365d']}% | "
                f"{r['largest_batch_within_180d']} (n={r['largest_batch_size']}) |"
            )

    L += [
        "",
        "## 3. MLS Primary Transfer Window",
        "",
        "Sourced league reference dates. The convention is defensible as a "
        "*recruitment* decision point only if a club could still act at the "
        "prediction date — that is, the window had not yet closed.",
        "",
        "| Feature season | Prediction date | Primary window | Confidence | Position of prediction date | Actionable |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in res["windows"]:
        window = (f"{r['primary_open']} → {r['primary_close']}"
                  if r["primary_open"] else f"(unsourced) → {r['primary_close']}")
        L.append(f"| {r['feature_season']} | {r['prediction_date']} | {window} | "
                 f"{r['confidence']} | {r['prediction_date_position']} | "
                 f"{'yes' if r['actionable'] else '**no**'} |")

    b = res.get("boundary", {})
    if b and not b.get("skipped"):
        L += [
            "",
            "## 4. Window-boundary transfer dating",
            "",
            f"MLS outbound moves from {cfg.require('seasons', 'panel_first')}: "
            f"**{b['mls_outbound_total']:,}**, of which "
            f"**{b['window_boundary']:,} ({100 * b['boundary_share']:.1f}%)** carry a "
            "window-boundary date rather than a true event date.",
            "",
            f"Fee-bearing share: {100 * b['fee_rate_day_precision']:.1f}% of "
            f"day-precision moves versus {100 * b['fee_rate_boundary']:.1f}% of "
            "boundary-dated moves — consistent with boundary dating marking "
            "contract expiries and free departures more often than negotiated sales.",
            "",
            "| Boundary stamp | Moves | With fee | Median interval (d) | Max interval (d) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for stamp, s in b["by_stamp"].items():
            L.append(f"| `{stamp}` | {s['n']} | {s['with_fee']} | "
                     f"{s['median_interval_days']} | {s['max_interval_days']} |")
        L += [
            "",
            "### Classification at each prediction date",
            "",
            "`known` — the event had certainly occurred. `future` — it certainly "
            "had not. `ambiguous` — the plausible interval straddles the "
            "prediction date, so no single answer is defensible.",
            "",
            "| Feature season | Prediction date | Known | Future | Ambiguous | … with a fee | Ambiguous stamps |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for r in b["per_prediction_date"]:
            L.append(f"| {r['feature_season']} | {r['prediction_date']} | {r['known']} | "
                     f"{r['future']} | {r['ambiguous']} | {r['ambiguous_with_fee']} | "
                     f"{r['ambiguous_stamps'] or '—'} |")

    L += ["", "---", "",
          "Interpretation, decisions taken and their consequences are recorded in "
          "`METHODOLOGY.md` and `LEAKAGE_AUDIT.md`. This report is the evidence, "
          "not the argument.", ""]
    return "\n".join(L)


def run(cfg: Config) -> dict:
    interim = cfg.path("interim")
    processed = cfg.path("processed")
    res = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "as_of_date": str(cfg.as_of_date),
        "overlay_enabled": cfg.overlay_enabled,
        "mlspa": check_mlspa_releases(cfg, interim),
        "valuations": check_valuation_batches(cfg, interim, processed),
        "windows": check_transfer_windows(cfg),
        "boundary": check_boundary_dating(cfg, interim),
    }
    reports = cfg.path("reports")
    (reports / "prediction_date_validation.md").write_text(render(cfg, res), encoding="utf-8")
    (reports / "prediction_date_validation.json").write_text(
        jsonio.dumps(res), encoding="utf-8")
    log.info("report written: %s", reports / "prediction_date_validation.md")

    failures = [r for r in res["mlspa"] if not r["holds"]]
    if failures:
        log.error("MLSPA release calendar violates the convention in %d season(s): %s",
                  len(failures), [r["season"] for r in failures])
    unsourced = WindowCalendar.from_config(cfg).unsourced_years()
    if unsourced:
        log.warning("transfer-window dates not sourced for: %s "
                    "(conservative fallback close applied)", unsourced)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    run(load_config(a.config))


if __name__ == "__main__":
    main()
