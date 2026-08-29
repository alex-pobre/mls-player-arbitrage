"""Parse raw downloads into typed, deduplicated interim tables (Parquet).

Scope: parsing, typing, deduplication and provenance only. No joining across
sources, no derived metrics, no feature engineering -- those belong to later
phases.

Two grain decisions matter more than anything else here, and both exist to make
point-in-time correctness possible later (Phase 1 gate condition C):

* ``asa_player_salaries`` keeps grain ``player x season x mlspa_release``.
  Collapsing to one row per player-season would discard the publication date
  and turn compensation into an undated annual attribute -- a standing leakage
  hazard.
* ``tm_player_valuations`` keeps grain ``player x valuation_date``.
  Transfermarkt revalues in batches roughly twice a year; "the 2023 value" is
  not a well-defined quantity.

Usage:
    python -m src.data.build_interim
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
from pathlib import Path

import pandas as pd

from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _read_asa(raw_dir: Path, slug: str, season: int | None = None) -> list[dict]:
    name = f"{slug}__{season}.json" if season is not None else f"{slug}.json"
    p = raw_dir / name
    if not p.exists():
        raise FileNotFoundError(f"missing raw file {p} -- run src.data.acquire_asa first")
    return json.loads(p.read_text(encoding="utf-8"))


def _concat_seasons(raw_dir: Path, slug: str, seasons: list[int]) -> pd.DataFrame:
    """Load a season-scoped endpoint across seasons, stamping the season column."""
    frames = []
    for s in seasons:
        rows = _read_asa(raw_dir, slug, s)
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df.insert(0, "season", s)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _normalize_team_id(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten ASA's polymorphic ``team_id`` into explicit columns.

    CORRECTION TO A PHASE 1 ASSUMPTION. Discovery assumed a player-season-team
    grain. In fact ASA aggregates a player's entire season into ONE row even
    when he played for several clubs, and ``team_id`` becomes a *list* in that
    case (observed: 29 of 828 rows in 2023, ~3.5%). The true grain is
    ``player x season``.

    This matters beyond parsing: for a multi-club season the performance totals
    are pooled across clubs, so the player's output cannot be cleanly attributed
    to one team environment. Team-strength adjustment (brief section 14) has to
    handle these rows deliberately.

    Produces:
        team_ids            comma-joined club IDs, always populated
        n_teams             how many clubs that season
        multi_club_season   True when n_teams > 1
        team_id             the club ID when unambiguous, otherwise NULL

    ``team_id`` is deliberately left NULL for multi-club seasons rather than
    silently taking the first element: the list order is not documented as
    chronological, so picking one would invent an attribution.
    """
    if "team_id" not in df.columns or df.empty:
        return df

    def as_list(v):
        if isinstance(v, list):
            return [str(x) for x in v]
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return []
        return [str(v)]

    lists = df["team_id"].map(as_list)
    df = df.copy()
    df["team_ids"] = lists.map(lambda xs: ",".join(xs))
    df["n_teams"] = lists.map(len).astype("int16")
    df["multi_club_season"] = df["n_teams"] > 1
    df["team_id"] = [xs[0] if len(xs) == 1 else None for xs in lists]
    return df


def _to_num(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _write(df: pd.DataFrame, out_dir: Path, name: str) -> dict:
    path = out_dir / f"{name}.parquet"
    df.to_parquet(path, index=False)
    log.info("wrote %-38s %7d rows  %3d cols", name, len(df), df.shape[1])
    return {"rows": int(len(df)), "columns": int(df.shape[1]), "path": path.name}


# --------------------------------------------------------------------------
# ASA tables
# --------------------------------------------------------------------------

def build_asa(cfg: Config, out_dir: Path) -> dict:
    raw = cfg.path("raw") / "asa"
    seasons = cfg.seasons
    summary: dict = {}

    # -- players (career-level profile) ------------------------------------
    players = pd.DataFrame(_read_asa(raw, "players"))
    # season_name is a LIST of every season the player appears in, including
    # seasons after any historical prediction date. It leaks survival and
    # continued employment, so it is dropped here rather than carried forward
    # and relied upon by accident. Population frames are built from the
    # season-scoped performance tables instead. See DISCOVERY.md 7.2.
    leaky = [c for c in ("season_name",) if c in players.columns]
    players = players.drop(columns=leaky)
    players["birth_date"] = pd.to_datetime(players["birth_date"], errors="coerce")
    players = _to_num(players, ["height_ft", "height_in", "weight_lb"])
    # Convert to metric so height is a single comparable number.
    if {"height_ft", "height_in"}.issubset(players.columns):
        players["height_cm"] = (
            players["height_ft"] * 30.48 + players["height_in"] * 2.54
        ).round(1)
    players = players.drop_duplicates(subset=["player_id"])
    summary["asa_players"] = _write(players, out_dir, "asa_players")
    summary["asa_players"]["dropped_leaky_columns"] = leaky

    # -- player season performance: xgoals ---------------------------------
    xg = _concat_seasons(raw, "players__xgoals", seasons)
    xg = _to_num(xg, [
        "minutes_played", "shots", "shots_on_target", "goals", "xgoals", "xplace",
        "goals_minus_xgoals", "key_passes", "primary_assists", "xassists",
        "primary_assists_minus_xassists", "goals_plus_primary_assists",
        "xgoals_plus_xassists", "points_added", "xpoints_added",
    ])
    xg = _normalize_team_id(xg)
    xg = xg.drop_duplicates(subset=["player_id", "season"])
    summary["asa_player_xgoals"] = _write(xg, out_dir, "asa_player_xgoals")

    # -- player season performance: xpass ----------------------------------
    xp = _concat_seasons(raw, "players__xpass", seasons)
    xp = _to_num(xp, [
        "minutes_played", "attempted_passes", "pass_completion_percentage",
        "xpass_completion_percentage", "passes_completed_over_expected",
        "passes_completed_over_expected_p100", "avg_distance_yds",
        "avg_vertical_distance_yds", "share_team_touches", "count_games",
    ])
    xp = _normalize_team_id(xp)
    xp = xp.drop_duplicates(subset=["player_id", "season"])
    summary["asa_player_xpass"] = _write(xp, out_dir, "asa_player_xpass")

    # -- player season performance: goals added (nested -> long) -----------
    ga = _build_goals_added(raw, "players__goals-added", seasons)
    summary["asa_player_goals_added"] = _write(ga, out_dir, "asa_player_goals_added")

    # -- goalkeepers (separate model, never compared to outfielders) -------
    gk_xg = _concat_seasons(raw, "goalkeepers__xgoals", seasons)
    if not gk_xg.empty:
        gk_xg = _to_num(gk_xg, [c for c in gk_xg.columns
                                if c not in ("player_id", "team_id", "season", "general_position")])
        gk_xg = _normalize_team_id(gk_xg)
        gk_xg = gk_xg.drop_duplicates(subset=["player_id", "season"])
    summary["asa_goalkeeper_xgoals"] = _write(gk_xg, out_dir, "asa_goalkeeper_xgoals")

    gk_ga = _build_goals_added(raw, "goalkeepers__goals-added", seasons)
    summary["asa_goalkeeper_goals_added"] = _write(gk_ga, out_dir, "asa_goalkeeper_goals_added")

    # -- salaries: EVENT grain, keyed on the MLSPA release date ------------
    sal = _concat_seasons(raw, "players__salaries", seasons)
    sal = _to_num(sal, ["base_salary", "guaranteed_compensation"])
    sal["mlspa_release"] = pd.to_datetime(sal["mlspa_release"], errors="coerce")
    # A player can legitimately appear twice in one release if he changed club,
    # so the club is part of the natural key.
    sal = _normalize_team_id(sal)
    sal = sal.drop_duplicates(subset=["player_id", "season", "mlspa_release", "team_ids"])
    sal = sal.sort_values(["player_id", "mlspa_release"])
    summary["asa_player_salaries"] = _write(sal, out_dir, "asa_player_salaries")

    # -- teams and team-season context -------------------------------------
    teams = pd.DataFrame(_read_asa(raw, "teams"))
    if "season_name" in teams.columns:
        teams = teams.drop(columns=["season_name"])
    teams = teams.drop_duplicates(subset=["team_id"])
    summary["asa_teams"] = _write(teams, out_dir, "asa_teams")

    for slug, name in (("teams__xgoals", "asa_team_xgoals"),
                       ("teams__xpass", "asa_team_xpass")):
        df = _concat_seasons(raw, slug, seasons)
        if not df.empty:
            df = _to_num(df, [c for c in df.columns if c not in ("team_id", "season")])
            df = df.drop_duplicates(subset=["team_id", "season"])
        summary[name] = _write(df, out_dir, name)

    team_ga = _build_goals_added(raw, "teams__goals-added", seasons, entity="team_id")
    summary["asa_team_goals_added"] = _write(team_ga, out_dir, "asa_team_goals_added")

    return summary


def _build_goals_added(
    raw: Path, slug: str, seasons: list[int], entity: str = "player_id"
) -> pd.DataFrame:
    """Explode ASA's nested goals-added payload into long form.

    Each row arrives with a ``data`` list of per-action-type dictionaries
    (Dribbling, Fouling, Interrupting, Passing, Receiving, Shooting; the
    goalkeeper variant uses Claiming, Fielding, Handling, Shotstopping,
    Sweeping). Long form keeps the interim layer faithful to the source;
    pivoting to feature columns is a Phase 4 concern.
    """
    records: list[dict] = []
    for season in seasons:
        for row in _read_asa(raw, slug, season):
            base = {k: v for k, v in row.items() if k != "data"}
            base["season"] = season
            for action in row.get("data") or []:
                rec = dict(base)
                rec["action_type"] = action.get("action_type")
                rec["goals_added_raw"] = action.get("goals_added_raw")
                rec["goals_added_above_avg"] = action.get("goals_added_above_avg")
                rec["count_actions"] = action.get("count_actions")
                records.append(rec)
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df = _to_num(df, ["minutes_played", "goals_added_raw",
                      "goals_added_above_avg", "count_actions"])
    if entity != "team_id":
        df = _normalize_team_id(df)
    return df.drop_duplicates(subset=[entity, "season", "action_type"])


# --------------------------------------------------------------------------
# Transfermarkt tables
# --------------------------------------------------------------------------

# Whitelist for tm_players. Everything omitted is an as-of-today snapshot with
# no observation date -- market_value_in_eur, highest_market_value_in_eur,
# international_caps, contract_expiration_date, current_club_* and last_season
# all encode information from after any historical prediction date.
# highest_market_value_in_eur is close to a labelled answer for the target.
# See DISCOVERY.md 7.1. Market-value features come exclusively from
# tm_player_valuations, date-filtered.
TM_PLAYER_SAFE_COLUMNS = [
    "player_id", "name", "first_name", "last_name",
    "date_of_birth", "country_of_birth", "country_of_citizenship",
    "position", "sub_position", "foot", "height_in_cm",
]


def build_transfermarkt(cfg: Config, out_dir: Path) -> dict:
    raw = cfg.path("raw") / "transfermarkt"
    summary: dict = {}

    if not cfg.overlay_enabled:
        log.warning("market-value overlay disabled -- no Transfermarkt interim tables built")
        return {"skipped": True, "reason": "enable_market_value_overlay=false"}

    def read(table: str) -> pd.DataFrame:
        p = raw / f"{table}.csv.gz"
        if not p.exists():
            raise FileNotFoundError(
                f"missing {p} -- run src.data.acquire_transfermarkt first"
            )
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            return pd.read_csv(fh, low_memory=False)

    as_of = pd.Timestamp(cfg.as_of_date)

    # -- players: biography only, snapshot fields excluded -----------------
    pl = read("players")
    dropped = [c for c in pl.columns if c not in TM_PLAYER_SAFE_COLUMNS]
    pl = pl[[c for c in TM_PLAYER_SAFE_COLUMNS if c in pl.columns]].copy()
    pl["date_of_birth"] = pd.to_datetime(pl["date_of_birth"], errors="coerce")
    pl["player_id"] = pl["player_id"].astype(str)
    pl = pl.drop_duplicates(subset=["player_id"])
    summary["tm_players"] = _write(pl, out_dir, "tm_players")
    summary["tm_players"]["dropped_snapshot_columns"] = dropped

    # -- valuations: EVENT grain -------------------------------------------
    pv = read("player_valuations")
    pv["player_id"] = pv["player_id"].astype(str)
    pv["date"] = pd.to_datetime(pv["date"], errors="coerce")
    pv["market_value_in_eur"] = pd.to_numeric(pv["market_value_in_eur"], errors="coerce")
    n_future = int((pv["date"] > as_of).sum())
    if n_future:
        log.warning("dropping %d valuation rows dated after as_of_date %s", n_future, as_of.date())
        pv = pv[pv["date"] <= as_of]
    pv = pv.drop_duplicates(subset=["player_id", "date"]).sort_values(["player_id", "date"])
    summary["tm_player_valuations"] = _write(pv, out_dir, "tm_player_valuations")
    summary["tm_player_valuations"]["dropped_future_dated"] = n_future

    # -- transfers: quarantine future-dated placeholder rows ---------------
    tr = read("transfers")
    tr["player_id"] = tr["player_id"].astype(str)
    tr["transfer_date"] = pd.to_datetime(tr["transfer_date"], errors="coerce")
    tr = _to_num(tr, ["transfer_fee", "market_value_in_eur"])
    for c in ("from_club_id", "to_club_id"):
        tr[c] = tr[c].astype("Int64").astype(str)

    # -- future-dated rows: hard exclusion, named and counted ---------------
    # 492 rows were observed dated after 2026-08-26, 385 of them on 2026-12-31.
    # These are contract-end markers, not transfer events; ingesting them
    # fabricates future transfers. Quarantined to a sibling table rather than
    # deleted, with a specific reason per row, so the exclusion is auditable.
    placeholder_md = set(cfg.require("data_quality", "transfer_placeholder_month_days"))
    month_day = tr["transfer_date"].dt.strftime("%m-%d")

    future_mask = tr["transfer_date"] > as_of
    quarantine = tr[future_mask].copy()
    q_md = quarantine["transfer_date"].dt.strftime("%m-%d")
    quarantine["quarantine_reason"] = [
        "future_dated_contract_end_placeholder" if m in placeholder_md
        else "future_dated_other"
        for m in q_md
    ]
    tr = tr[~future_mask].copy()

    # -- historical rows on window-boundary dates: FLAGGED, NOT REMOVED -----
    # Deliberately not quarantined. 19.7% of historical transfers fall on
    # 01-01, 06-30 or 12-31 because those are transfer-window boundaries that
    # Transfermarkt rounds to -- and 810 of them carry a genuine reported fee
    # (e.g. Amadou Haidara EUR 2.0m, Juninho EUR 5.0m). Excluding the pattern
    # wholesale would discard ~34,000 real transfers.
    #
    # What the pattern actually signals is low DATE PRECISION: a move recorded
    # on 01-01 may have happened in late December. That matters for
    # point-in-time joins near a window boundary, so it is carried as a column
    # for later phases to handle rather than treated as a data defect.
    tr["date_precision"] = [
        "window_boundary" if m in placeholder_md else "day"
        for m in month_day[~future_mask]
    ]
    n_imprecise = int((tr["date_precision"] == "window_boundary").sum())

    summary["tm_transfers"] = _write(tr, out_dir, "tm_transfers")
    summary["tm_transfers"]["window_boundary_dated"] = n_imprecise
    summary["tm_transfers_quarantined"] = _write(
        quarantine, out_dir, "tm_transfers_quarantined"
    )
    summary["tm_transfers_quarantined"]["reasons"] = {
        str(k): int(v) for k, v in quarantine["quarantine_reason"].value_counts().items()
    }
    log.info("transfers: %d active (%d window-boundary dated), %d quarantined %s",
             len(tr), n_imprecise, len(quarantine),
             dict(quarantine["quarantine_reason"].value_counts()))

    # -- clubs / competitions: present-day snapshots ------------------------
    # clubs.csv records each club's CURRENT league only, so it cannot say which
    # competition a club was in historically. Carried for names and IDs; never
    # use domestic_competition_id as a historical fact.
    cl = read("clubs")
    cl["club_id"] = cl["club_id"].astype(str)
    cl = cl.drop_duplicates(subset=["club_id"])
    summary["tm_clubs"] = _write(cl, out_dir, "tm_clubs")

    comp = read("competitions")
    summary["tm_competitions"] = _write(comp, out_dir, "tm_competitions")

    return summary


# --------------------------------------------------------------------------

def build(cfg: Config) -> dict:
    out_dir = cfg.path("interim")
    summary = {
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "as_of_date": str(cfg.as_of_date),
        "overlay_enabled": cfg.overlay_enabled,
        "asa": build_asa(cfg, out_dir),
        "transfermarkt": build_transfermarkt(cfg, out_dir),
    }
    (out_dir / "_build_summary.json").write_text(
        jsonio.dumps(summary), encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    build(cfg)
    log.info("interim build complete")


if __name__ == "__main__":
    main()
