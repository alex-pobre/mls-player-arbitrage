"""Point-in-time primitives: prediction dates, as-of joins, event intervals.

Everything in this module exists to answer one question the brief asks
repeatedly (sections 20, 24, 25, 47):

    *What exactly did the model know when making each historical prediction?*

Three ideas carry the weight.

**1. The prediction date is explicit and per-observation.**
A feature season ``T`` maps to a prediction date of 1 February of ``T+1``.
Nothing is joined "by season"; everything is joined against that timestamp.

**2. As-of joins never look forward.**
:func:`asof_join` takes the last event at or before the prediction date. It
also returns the observation's own date and its staleness, so a feature built
from a 400-day-old valuation is visibly different from one built on a
six-week-old valuation instead of silently identical.

**3. A recorded date is not always an event date.**
Transfermarkt rounds 19.7% of transfers to a transfer-window boundary
(``01-01``, ``06-30``, ``12-31``). For those rows the stamped date means
"somewhere in this window", so a single timestamp cannot decide whether the
event preceded a prediction date. :func:`resolve_event_interval` converts each
transfer into ``[event_earliest, event_latest]`` and
:func:`classify_against_date` sorts events into ``known`` / ``future`` /
``ambiguous`` against a prediction date. Ambiguous events are counted and
excluded, never guessed at -- see ``METHODOLOGY.md`` and
``reports/prediction_date_validation.md`` for the reasoning and the counts.

The asymmetry matters. ``01-01`` is an *opening* boundary: the MLS Primary
Transfer Window it opens has stayed open until late April or later in every
season on record, so a transfer stamped ``01-01`` of year Y is **not** knowable
on 1 February of year Y. ``12-31`` is a *closing* boundary, and MLS contracts
run to 31 December, so it stamps a departure whose effective date is that day --
knowable one month later. Treating the two identically would either discard
real information or import future information, depending on which way the
simplification went.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Iterable, Literal

import pandas as pd

from src.utils.config import Config

KNOWN, FUTURE, AMBIGUOUS = "known", "future", "ambiguous"

EventStatus = Literal["known", "future", "ambiguous"]


# --------------------------------------------------------------------------
# prediction dates
# --------------------------------------------------------------------------

def prediction_date(cfg: Config, feature_season: int) -> pd.Timestamp:
    """Prediction date for a feature season.

    Season ``T`` is predicted from at 1 February of ``T+1``: after season T has
    concluded, after the final MLSPA compensation release for T, after the
    late-autumn Transfermarkt valuation batch, and at or immediately before the
    opening of the MLS Primary Transfer Window -- the moment a sporting director
    can still act on the conclusion.

    >>> from src.utils.config import load_config
    >>> str(prediction_date(load_config(), 2023).date())
    '2024-02-01'
    """
    month = int(cfg.require("prediction", "month"))
    day = int(cfg.require("prediction", "day"))
    return pd.Timestamp(dt.date(feature_season + 1, month, day))


# --------------------------------------------------------------------------
# as-of joins
# --------------------------------------------------------------------------

def asof_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    left_on: str,
    right_on: str,
    by: str | list[str],
    suffix: str,
    value_columns: Iterable[str],
) -> pd.DataFrame:
    """Attach the most recent ``right`` observation at or before ``left``'s date.

    A thin, opinionated wrapper over :func:`pandas.merge_asof` that adds the
    two things a leakage-conscious pipeline always needs and ``merge_asof``
    does not provide:

    * ``<suffix>_observed_at`` -- the date of the observation actually used, so
      the provenance of every value is inspectable;
    * ``<suffix>_staleness_days`` -- how old that observation was at the
      prediction date, so "we had a fresh number" and "we carried a number
      forward for 14 months" are distinguishable downstream.

    ``direction="backward"`` and ``allow_exact_matches=True`` encode the rule:
    an observation published *on* the prediction date is knowable; one
    published the day after is not.

    Parameters
    ----------
    left, right:
        Both are sorted internally; callers need not pre-sort.
    left_on, right_on:
        Datetime columns to align on.
    by:
        Key(s) matched exactly before the temporal search (normally the
        canonical player id).
    suffix:
        Prefix for the two provenance columns this function adds.
    value_columns:
        Columns carried over from ``right``. Anything not listed is dropped, so
        an unreviewed column cannot arrive by accident.
    """
    by_cols = [by] if isinstance(by, str) else list(by)
    keep = by_cols + [right_on] + [c for c in value_columns if c != right_on]
    r = right[keep].dropna(subset=[right_on]).copy()
    l = left.copy()
    # Parquet round-trips can hand back second- and microsecond-resolution
    # datetimes from different tables. merge_asof refuses to align mismatched
    # resolutions, so both keys are normalised rather than left to chance.
    l[left_on] = pd.to_datetime(l[left_on]).astype("datetime64[ns]")
    r[right_on] = pd.to_datetime(r[right_on]).astype("datetime64[ns]")
    r = r.sort_values(right_on)
    l = l.sort_values(left_on)

    merged = pd.merge_asof(
        l, r,
        left_on=left_on, right_on=right_on,
        by=by_cols,
        direction="backward",
        allow_exact_matches=True,
        suffixes=("", f"_{suffix}"),
    )
    observed_col = f"{suffix}_observed_at"
    raw_key = right_on if right_on not in l.columns else f"{right_on}_{suffix}"
    merged[observed_col] = merged[raw_key]
    merged[f"{suffix}_staleness_days"] = (
        merged[left_on] - merged[observed_col]
    ).dt.days
    # The raw key is dropped once its value is safely in the provenance column.
    # Leaving both would put the same date under two names, and a duplicated
    # column is a column somebody eventually uses without knowing what it is.
    return merged.drop(columns=[raw_key])


# --------------------------------------------------------------------------
# transfer-window calendar
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class WindowCalendar:
    """MLS transfer-window reference dates, loaded from configuration.

    Reference data, never derived from a dataset. ``fallback_*`` are the widest
    closes observed across 2015-2026 and are used for a year whose window could
    not be sourced -- deliberately conservative, since a wider window can only
    move an event from ``known`` to ``ambiguous``, never the reverse.
    """

    windows: dict[int, dict]
    fallback_primary_close_md: str
    fallback_secondary_close_md: str

    @classmethod
    def from_config(cls, cfg: Config) -> "WindowCalendar":
        raw = cfg.require("prediction", "mls_transfer_windows")
        fb = cfg.require("prediction", "window_close_fallback")
        return cls(
            windows={int(k): v for k, v in raw.items()},
            fallback_primary_close_md=str(fb["primary"]),
            fallback_secondary_close_md=str(fb["secondary"]),
        )

    def close(self, year: int, window: str) -> pd.Timestamp:
        """Close date of ``window`` ("primary"/"secondary") in ``year``.

        Falls back to the widest observed close for that window type when the
        year is absent or its dates were never sourced.
        """
        spec = self.windows.get(year, {})
        entry = (spec.get(window) or {}) if isinstance(spec, dict) else {}
        value = entry.get("close")
        if value:
            return pd.Timestamp(value)
        md = (self.fallback_primary_close_md if window == "primary"
              else self.fallback_secondary_close_md)
        return pd.Timestamp(f"{year}-{md}")

    def open(self, year: int, window: str = "primary") -> pd.Timestamp | None:
        """Open date of ``window`` in ``year``, or ``None`` if never sourced."""
        spec = self.windows.get(year, {})
        entry = (spec.get(window) or {}) if isinstance(spec, dict) else {}
        value = entry.get("open")
        return pd.Timestamp(value) if value else None

    def confidence(self, year: int) -> str:
        return str(self.windows.get(year, {}).get("confidence", "unknown"))

    def unsourced_years(self) -> list[int]:
        return sorted(y for y, s in self.windows.items()
                      if str(s.get("confidence")) != "sourced")


# --------------------------------------------------------------------------
# event intervals
# --------------------------------------------------------------------------

def resolve_event_interval(
    dates: pd.Series,
    precision: pd.Series,
    calendar: WindowCalendar,
    rules: dict,
) -> pd.DataFrame:
    """Convert recorded transfer dates into plausible event intervals.

    Returns a frame with ``event_earliest``, ``event_latest`` and
    ``interval_days``, aligned to the input index.

    A ``day``-precision row collapses to a point. A ``window_boundary`` row is
    expanded according to ``rules`` (config ``prediction.boundary_interval_rules``):

    ``anchor: exact``
        The boundary closes a period rather than opening one, so the stamped
        date is the effective date. Used for ``12-31``: MLS contracts run to
        31 December and the departure takes effect that day.

    ``anchor: open``
        The boundary opens a window, so the true event lies somewhere between
        the stamp and that window's close. Used for ``01-01`` (primary window)
        and ``06-30`` (secondary window).
    """
    d = pd.to_datetime(dates)
    md = d.dt.strftime("%m-%d")
    years = d.dt.year

    earliest = d.copy()
    latest = d.copy()

    boundary = precision.astype(str).eq("window_boundary")
    for stamp, rule in rules.items():
        sel = boundary & md.eq(str(stamp))
        if not sel.any():
            continue
        if str(rule.get("anchor")) == "exact":
            continue  # earliest == latest == the stamped date
        window = str(rule.get("window", "primary"))
        latest.loc[sel] = [
            calendar.close(int(y), window) for y in years[sel]
        ]

    # A close that precedes the stamp (a badly sourced year) would invert the
    # interval; clamp rather than silently produce a negative span.
    latest = latest.where(latest >= earliest, earliest)

    return pd.DataFrame(
        {
            "event_earliest": earliest,
            "event_latest": latest,
            "interval_days": (latest - earliest).dt.days,
        },
        index=dates.index,
    )


def classify_against_date(
    intervals: pd.DataFrame, as_of: pd.Timestamp | dt.date
) -> pd.Series:
    """Sort events into ``known`` / ``future`` / ``ambiguous`` at a date.

    * ``known``     -- ``event_latest <= as_of``: the event had certainly
      happened, whatever the true date within the interval.
    * ``future``    -- ``event_earliest > as_of``: it certainly had not.
    * ``ambiguous`` -- the interval straddles ``as_of``.

    Ambiguous events are excluded from both the feature side and the target
    side and reported as a count. Assigning them either way would be a guess:
    calling them known imports information the club may not have had, and
    calling them future asserts an event had not occurred when it may have.
    """
    ts = pd.Timestamp(as_of)
    known = intervals["event_latest"] <= ts
    future = intervals["event_earliest"] > ts
    out = pd.Series(AMBIGUOUS, index=intervals.index, dtype="object")
    out[known] = KNOWN
    out[future] = FUTURE
    return out


def annotate_transfers(cfg: Config, transfers: pd.DataFrame) -> pd.DataFrame:
    """Attach event-interval columns to an interim transfers table.

    Convenience wrapper so callers do not each rebuild the calendar and rules.
    """
    calendar = WindowCalendar.from_config(cfg)
    rules = cfg.require("prediction", "boundary_interval_rules")
    intervals = resolve_event_interval(
        transfers["transfer_date"], transfers["date_precision"], calendar, rules
    )
    return pd.concat([transfers, intervals], axis=1)
