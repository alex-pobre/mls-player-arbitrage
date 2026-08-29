"""Automated data-quality checks and report.

Every number in the generated report is computed from the actual interim
tables. Nothing here is illustrative.

Checks fail **loudly**: any ``ERROR``-severity failure makes the process exit
non-zero, so a regression breaks a pipeline run rather than quietly degrading a
model months later.

Two checks exist specifically to stop the defects found during discovery from
silently returning (Phase 1 gate condition B):

* ``DQ-001`` -- ASA's silent 10,000-row response cap.
* ``DQ-010`` -- Transfermarkt survivorship pruning and coverage collapse.

Usage:
    python -m src.data.quality
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

PASS, FAIL, WARN, SKIP = "PASS", "FAIL", "WARN", "SKIP"
ERROR, WARNING, INFO = "ERROR", "WARNING", "INFO"


@dataclass
class CheckResult:
    id: str
    name: str
    severity: str
    status: str
    n_affected: int = 0
    detail: str = ""
    evidence: dict = field(default_factory=dict)

    @property
    def blocking(self) -> bool:
        return self.severity == ERROR and self.status == FAIL


class QualityReport:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.results: list[CheckResult] = []
        self.metrics: dict = {}

    def add(self, r: CheckResult) -> None:
        self.results.append(r)
        level = log.error if r.blocking else (log.warning if r.status in (FAIL, WARN) else log.info)
        level("%-8s %-6s %-52s %s", r.id, r.status, r.name,
              f"n={r.n_affected} {r.detail}".strip())

    @property
    def blocking_failures(self) -> list[CheckResult]:
        return [r for r in self.results if r.blocking]


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------

def check_asa_truncation(cfg: Config, rep: QualityReport) -> None:
    """DQ-001 -- ASA silent response truncation.

    Two independent signals. A response sitting exactly on the cap is presumed
    truncated. A completed season falling under the expected row floor means a
    partial or failed download.
    """
    manifest_path = cfg.path("raw") / "asa" / "_manifest.json"
    if not manifest_path.exists():
        rep.add(CheckResult("DQ-001", "ASA response not truncated at row cap",
                            ERROR, SKIP, detail="no acquisition manifest found"))
        return

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cap = int(cfg.require("sources", "asa", "response_row_cap"))
    at_cap = []
    for table, spec in manifest["endpoints"].items():
        if spec.get("season_scoped"):
            for season, n in spec["rows_by_season"].items():
                if n >= cap:
                    at_cap.append(f"{table}[{season}]={n}")
        elif spec["rows_total"] >= cap:
            at_cap.append(f"{table}={spec['rows_total']}")

    rep.add(CheckResult(
        "DQ-001", "ASA response not truncated at row cap", ERROR,
        FAIL if at_cap else PASS, len(at_cap),
        detail=(f"responses at/above the {cap}-row cap: {', '.join(at_cap)}"
                if at_cap else f"no response reached the {cap}-row cap"),
        evidence={"row_cap": cap, "at_cap": at_cap},
    ))

    # Row-count floor for completed seasons.
    floor = int(cfg.require("data_quality", "min_player_seasons_per_completed_season"))
    completed = set(str(s) for s in cfg.completed_seasons)
    xg = manifest["endpoints"].get("player_xgoals", {})
    low = {s: n for s, n in (xg.get("rows_by_season") or {}).items()
           if s in completed and n < floor}
    rep.add(CheckResult(
        "DQ-002", "ASA player-season rows meet per-season floor", ERROR,
        FAIL if low else PASS, len(low),
        detail=(f"seasons below the {floor}-row floor: {low}" if low
                else f"all completed seasons at or above {floor} rows"),
        evidence={"floor": floor, "below_floor": low},
    ))


def check_identifiers(interim: Path, rep: QualityReport) -> None:
    """DQ-003/004 -- missing IDs and duplicate player-season records."""
    xg = pd.read_parquet(interim / "asa_player_xgoals.parquet")

    missing = int(xg["player_id"].isna().sum() + (xg["player_id"] == "").sum())
    rep.add(CheckResult("DQ-003", "No missing player IDs in performance data",
                        ERROR, FAIL if missing else PASS, missing))

    # ASA aggregates a whole season into one row per player even across clubs,
    # so the grain is player x season -- see build_interim._normalize_team_id.
    dup = int(xg.duplicated(subset=["player_id", "season"]).sum())
    rep.add(CheckResult("DQ-004", "No duplicate player-season rows",
                        ERROR, FAIL if dup else PASS, dup))

    # Multi-club seasons are expected (mid-season moves) but their performance
    # totals are pooled across clubs, so team-context features cannot attribute
    # them to one environment. Quantified here so the count stays visible.
    multi = int(xg["multi_club_season"].sum()) if "multi_club_season" in xg.columns else 0
    unattributed = int(xg["team_id"].isna().sum())
    rep.add(CheckResult(
        "DQ-005", "Multi-club player-seasons quantified", INFO, PASS, multi,
        detail=f"{multi} player-seasons span >1 club; {unattributed} rows have no "
               f"single-club attribution and need explicit handling in team-context features",
        evidence={"multi_club_seasons": multi, "unattributed_rows": unattributed},
    ))


def check_plausibility(cfg: Config, interim: Path, rep: QualityReport) -> None:
    """DQ-006..009 -- ages, minutes, salaries, dates within possible bounds."""
    dq = cfg.require("data_quality")
    players = pd.read_parquet(interim / "asa_players.parquet")
    xg = pd.read_parquet(interim / "asa_player_xgoals.parquet")
    sal = pd.read_parquet(interim / "asa_player_salaries.parquet")

    # Age at the midpoint of each season played.
    ages = xg.merge(players[["player_id", "birth_date"]], on="player_id", how="left")
    season_mid = pd.to_datetime(ages["season"].astype(str) + "-07-01")
    ages["age"] = (season_mid - ages["birth_date"]).dt.days / 365.25
    bad_age = ages[
        ages["age"].notna()
        & (~ages["age"].between(dq["min_player_age"], dq["max_player_age"]))
    ]
    rep.add(CheckResult(
        "DQ-006", "Player ages within plausible bounds", ERROR,
        FAIL if len(bad_age) else PASS, len(bad_age),
        detail=f"outside [{dq['min_player_age']}, {dq['max_player_age']}] years",
    ))
    missing_dob = int(ages["birth_date"].isna().sum())
    rep.add(CheckResult("DQ-007", "Birth date present for performance rows",
                        WARNING, WARN if missing_dob else PASS, missing_dob))

    bad_min = xg[(xg["minutes_played"] < 0) | (xg["minutes_played"] > dq["max_season_minutes"])]
    rep.add(CheckResult(
        "DQ-008", "Season minutes within possible bounds", ERROR,
        FAIL if len(bad_min) else PASS, len(bad_min),
        detail=f"outside [0, {dq['max_season_minutes']}]",
    ))

    neg = sal[(sal["base_salary"] < 0) | (sal["guaranteed_compensation"] < 0)]
    huge = sal[sal["guaranteed_compensation"] > dq["max_salary_usd"]]
    rep.add(CheckResult("DQ-009a", "No negative salaries", ERROR,
                        FAIL if len(neg) else PASS, len(neg)))
    rep.add(CheckResult("DQ-009b", "No implausibly large salaries", WARNING,
                        WARN if len(huge) else PASS, len(huge),
                        detail=f"above ${dq['max_salary_usd']:,}"))

    # Guaranteed compensation below base salary is definitionally impossible.
    inverted = sal[
        sal["base_salary"].notna() & sal["guaranteed_compensation"].notna()
        & (sal["guaranteed_compensation"] < sal["base_salary"] * 0.999)
    ]
    rep.add(CheckResult(
        "DQ-009c", "Guaranteed compensation >= base salary", WARNING,
        WARN if len(inverted) else PASS, len(inverted),
        detail="guaranteed compensation should never fall below base salary",
    ))


def check_future_information(cfg: Config, interim: Path, rep: QualityReport) -> None:
    """DQ-011..013 -- no record carries a date after the snapshot date.

    Brief section 11: "future information appearing in historical observations".
    """
    as_of = pd.Timestamp(cfg.as_of_date)

    sal = pd.read_parquet(interim / "asa_player_salaries.parquet")
    future_sal = int((sal["mlspa_release"] > as_of).sum())
    rep.add(CheckResult("DQ-011", "No salary release dated after snapshot",
                        ERROR, FAIL if future_sal else PASS, future_sal,
                        detail=f"as_of_date={as_of.date()}"))

    if not cfg.overlay_enabled:
        for cid, name in (("DQ-012", "No valuation dated after snapshot"),
                          ("DQ-013", "Future-dated transfers quarantined")):
            rep.add(CheckResult(cid, name, ERROR, SKIP, detail="overlay disabled"))
        return

    pv = pd.read_parquet(interim / "tm_player_valuations.parquet")
    future_pv = int((pv["date"] > as_of).sum())
    rep.add(CheckResult("DQ-012", "No valuation dated after snapshot", ERROR,
                        FAIL if future_pv else PASS, future_pv))

    tr = pd.read_parquet(interim / "tm_transfers.parquet")
    future_tr = int((tr["transfer_date"] > as_of).sum())
    q_path = interim / "tm_transfers_quarantined.parquet"
    n_quarantined = len(pd.read_parquet(q_path)) if q_path.exists() else 0
    rep.add(CheckResult(
        "DQ-013", "Future-dated transfers quarantined", ERROR,
        FAIL if future_tr else PASS, future_tr,
        detail=f"{n_quarantined} placeholder rows quarantined out of the active table",
        evidence={"quarantined": n_quarantined},
    ))


def check_no_future_dates_anywhere(cfg: Config, interim: Path, rep: QualityReport) -> None:
    """DQ-020 -- exhaustive sweep: no date in ANY interim table exceeds as_of_date.

    DQ-011/012/013 check the three tables we already know carry dates. This
    check makes no such assumption: it walks every Parquet file in the interim
    layer, finds every datetime column, and asserts none holds a value after the
    snapshot date. A new table or a new date column is covered automatically
    rather than needing someone to remember to add a check.

    The quarantine table is exempt -- holding future-dated rows is its purpose.
    """
    as_of = pd.Timestamp(cfg.as_of_date)
    offenders: dict[str, dict[str, int]] = {}
    scanned_tables = scanned_cols = 0

    for path in sorted(interim.glob("*.parquet")):
        if path.stem.endswith("_quarantined"):
            continue
        df = pd.read_parquet(path)
        scanned_tables += 1
        for col in df.columns:
            if not pd.api.types.is_datetime64_any_dtype(df[col]):
                continue
            scanned_cols += 1
            n = int((df[col] > as_of).sum())
            if n:
                offenders.setdefault(path.stem, {})[col] = n

    total = sum(sum(c.values()) for c in offenders.values())
    rep.add(CheckResult(
        "DQ-020", "No date in any interim table exceeds as_of_date", ERROR,
        FAIL if offenders else PASS, total,
        detail=(f"future-dated values found: {offenders}" if offenders
                else f"swept {scanned_cols} date columns across {scanned_tables} tables, "
                     f"none after {as_of.date()}"),
        evidence={"offenders": offenders, "tables_scanned": scanned_tables,
                  "date_columns_scanned": scanned_cols},
    ))


def check_transfer_exclusions(cfg: Config, interim: Path, rep: QualityReport) -> None:
    """DQ-021 -- quarantined rows are named and counted, not silently dropped.

    Also reports how many *retained* transfers sit on transfer-window boundary
    dates. Those are kept deliberately: the pattern signals imprecise dating,
    not a fabricated record, and many carry genuine fees.
    """
    if not cfg.overlay_enabled:
        rep.add(CheckResult("DQ-021", "Transfer exclusions named and counted",
                            ERROR, SKIP, detail="overlay disabled"))
        return

    q_path = interim / "tm_transfers_quarantined.parquet"
    if not q_path.exists():
        rep.add(CheckResult("DQ-021", "Transfer exclusions named and counted",
                            ERROR, FAIL, detail="quarantine table missing"))
        return

    q = pd.read_parquet(q_path)
    tr = pd.read_parquet(interim / "tm_transfers.parquet")

    unnamed = int(q["quarantine_reason"].isna().sum() + (q["quarantine_reason"] == "").sum()) \
        if "quarantine_reason" in q.columns else len(q)
    reasons = ({str(k): int(v) for k, v in q["quarantine_reason"].value_counts().items()}
               if "quarantine_reason" in q.columns else {})
    boundary = (int((tr["date_precision"] == "window_boundary").sum())
                if "date_precision" in tr.columns else 0)

    rep.add(CheckResult(
        "DQ-021", "Transfer exclusions named and counted", ERROR,
        FAIL if unnamed else PASS, len(q),
        detail=f"{len(q)} rows quarantined with named reasons {reasons}; "
               f"{boundary:,} retained rows flagged date_precision=window_boundary "
               f"(kept deliberately -- window-boundary dating, not fabrication)",
        evidence={"quarantine_reasons": reasons, "unnamed": unnamed,
                  "retained_window_boundary": boundary},
    ))


def check_transfers(cfg: Config, interim: Path, rep: QualityReport) -> None:
    """DQ-014/015 -- duplicate transfers and fee encoding."""
    if not cfg.overlay_enabled:
        rep.add(CheckResult("DQ-014", "No duplicate transfer records", WARNING,
                            SKIP, detail="overlay disabled"))
        return

    tr = pd.read_parquet(interim / "tm_transfers.parquet")
    dup = int(tr.duplicated(subset=["player_id", "transfer_date",
                                    "from_club_id", "to_club_id"]).sum())
    rep.add(CheckResult("DQ-014", "No duplicate transfer records", WARNING,
                        WARN if dup else PASS, dup))

    # transfer_fee == 0 conflates free transfer, loan, out-of-contract move and
    # undisclosed fee. There is no transfer_type column to separate them. This
    # is a documented limitation, surfaced here so it stays visible.
    # Scoped to MLS outbound moves in panel years -- the population the transfer
    # target is actually built from.
    clubs = pd.read_parquet(interim / "tm_clubs.parquet")
    mls_clubs = set(clubs.loc[
        clubs["domestic_competition_id"] == cfg.require(
            "sources", "transfermarkt", "mls_competition_id"), "club_id"])
    out = tr[tr["from_club_id"].isin(mls_clubs)
             & (tr["transfer_date"].dt.year >= int(cfg.require("seasons", "panel_first")))]
    zero = int((out["transfer_fee"] == 0).sum())
    null = int(out["transfer_fee"].isna().sum())
    pos = int((out["transfer_fee"] > 0).sum())
    rep.add(CheckResult(
        "DQ-015", "MLS outbound transfer fee encoding quantified", INFO, PASS, zero + null,
        detail=f"of {len(out)} MLS outbound moves -- fee>0: {pos}, fee==0: {zero}, "
               f"fee null: {null}; zero conflates free/loan/undisclosed "
               f"(no transfer_type column exists)",
        evidence={"positive": pos, "zero": zero, "null": null, "total": int(len(out))},
    ))


def check_club_consistency(cfg: Config, interim: Path, rep: QualityReport) -> None:
    """DQ-016 -- club identifiers referenced by performance data resolve."""
    xg = pd.read_parquet(interim / "asa_player_xgoals.parquet")
    teams = pd.read_parquet(interim / "asa_teams.parquet")
    known = set(teams["team_id"])
    unknown = sorted(set(xg["team_id"].dropna()) - known)
    rep.add(CheckResult(
        "DQ-016", "All performance team IDs resolve to a known club", ERROR,
        FAIL if unknown else PASS, len(unknown),
        detail=f"unresolved team_ids: {unknown[:5]}" if unknown else "",
    ))


def check_position_consistency(interim: Path, rep: QualityReport) -> None:
    """DQ-017 -- position labels are stable within a player-season."""
    xg = pd.read_parquet(interim / "asa_player_xgoals.parquet")
    per = xg.groupby(["player_id", "season"])["general_position"].nunique(dropna=True)
    inconsistent = int((per > 1).sum())
    rep.add(CheckResult(
        "DQ-017", "Position stable within player-season", WARNING,
        WARN if inconsistent else PASS, inconsistent,
        detail="player-seasons carrying more than one general_position "
               "(expected for genuine position changes; quantified, not corrected)",
    ))


def check_suspicious_changes(interim: Path, rep: QualityReport) -> None:
    """DQ-018 -- implausible year-on-year compensation jumps.

    Large moves are real in MLS (a Designated Player signing), so this reports
    rather than fails. It exists to catch a units error or a bad join.
    """
    sal = pd.read_parquet(interim / "asa_player_salaries.parquet")
    latest = (sal.sort_values("mlspa_release")
                 .groupby(["player_id", "season"], as_index=False)
                 .last())
    latest = latest.sort_values(["player_id", "season"])
    latest["prev"] = latest.groupby("player_id")["guaranteed_compensation"].shift(1)
    latest["ratio"] = latest["guaranteed_compensation"] / latest["prev"]
    extreme = latest[latest["ratio"] > 20]
    rep.add(CheckResult(
        "DQ-018", "Year-on-year compensation changes plausible", WARNING,
        WARN if len(extreme) else PASS, len(extreme),
        detail="player-seasons with >20x compensation growth "
               "(real for DP signings; flagged to catch unit/join errors)",
    ))


def check_transfermarkt_coverage(cfg: Config, rep: QualityReport, metrics: dict) -> None:
    """DQ-010 -- Transfermarkt coverage and survivorship pruning.

    The CC0 redistribution prunes players who leave the covered competitions,
    which biases market-value observation toward players who stayed. This check
    fails if coverage drops materially below what discovery documented, so a
    change in the redistribution's shape is detected rather than absorbed.
    """
    if not cfg.overlay_enabled:
        rep.add(CheckResult("DQ-010", "Transfermarkt coverage meets expectations",
                            ERROR, SKIP, detail="overlay disabled"))
        return

    expected: dict = cfg.require("data_quality", "expected_tm_coverage_min")
    observed = metrics.get("tm_coverage_by_season", {})
    below = {
        int(s): {"observed": round(observed.get(int(s), 0.0), 3), "expected_min": float(e)}
        for s, e in expected.items()
        if observed.get(int(s), 0.0) < float(e)
    }
    rep.add(CheckResult(
        "DQ-010", "Transfermarkt coverage meets expectations", ERROR,
        FAIL if below else PASS, len(below),
        detail=(f"seasons below documented coverage floor: {below}" if below
                else "all checked seasons at or above the documented floor"),
        evidence={"observed": {str(k): round(v, 3) for k, v in observed.items()},
                  "expected_min": expected},
    ))

    unmatched = metrics.get("population_unmatched", 0)
    total = metrics.get("population_size", 0) or 1
    rep.add(CheckResult(
        "DQ-019", "Population players unmatched to Transfermarkt quantified",
        INFO, PASS, unmatched,
        detail=f"{unmatched}/{total} ({100 * unmatched / total:.1f}%) of the "
               f"modelling population has no Transfermarkt record -- retained and "
               f"flagged, never dropped",
    ))


def check_serialised_verdicts(cfg: Config, rep: QualityReport) -> None:
    """DQ-022 -- a verdict in a generated document must be a verdict.

    The Phase 5 review found ``json.dumps(default=str)`` writing ``np.False_``
    as the **string** ``"False"``. There is no falsy string, so a coverage
    confound that had *failed* its check was rendered as one that had passed.
    No exception, no warning, a plausible document, an inverted conclusion.

    ``src/utils/jsonio`` fixed the writing. This checks the reading, which is a
    different guarantee: it re-opens every results document this pipeline
    generates and fails **loudly** if a declared-boolean field holds anything
    but a boolean, or if any value anywhere is a stringified scalar.

    ERROR severity on purpose. Every other safeguard in this project -- the
    tests, the leakage audit, the reviews -- reads output that this fault
    corrupts silently, so it is the one failure mode that survives them all. A
    warning would be read past.
    """
    reports = cfg.path("reports")
    documents = sorted(reports.glob("*.json"))
    processed = cfg.path("processed")
    documents += sorted(processed.glob("_*.json")) + sorted(cfg.path("interim").glob("_*.json"))

    findings: list[dict] = []
    for document in documents:
        # This check's own output does not exist yet on this run, and the
        # previous run's copy would be a stale verdict about stale data.
        if document.name == "data_quality.json":
            continue
        findings.extend(jsonio.audit_document(document))

    # The in-memory results too, before they are written. A CheckResult whose
    # own `blocking` or `status` had the wrong type would otherwise be caught
    # only on the next run, by which point the report has already been read.
    for r in rep.results:
        findings.extend(
            {**f, "document": "this run's check results"}
            for f in jsonio.find_stringified_scalars(asdict(r), f"$.{r.id}"))

    rep.add(CheckResult(
        "DQ-022", "No verdict serialised as a string", ERROR,
        FAIL if findings else PASS, len(findings),
        detail=(f"stringified verdicts found: "
                f"{[f['path'] for f in findings[:5]]}" if findings else
                f"{len(documents)} generated document(s) scanned; every "
                f"declared-boolean field holds a boolean"),
        evidence={"documents_scanned": [d.name for d in documents],
                  "findings": findings[:20],
                  "declared_boolean_fields": sorted(jsonio.BOOLEAN_FIELDS)},
    ))


# --------------------------------------------------------------------------
# descriptive metrics
# --------------------------------------------------------------------------

def compute_metrics(cfg: Config, interim: Path, processed: Path) -> dict:
    """Coverage and missingness metrics required by brief section 11."""
    m: dict = {}
    min_minutes = int(cfg.require("entity_resolution", "population_min_minutes"))

    xg = pd.read_parquet(interim / "asa_player_xgoals.parquet")
    sal = pd.read_parquet(interim / "asa_player_salaries.parquet")
    players = pd.read_parquet(interim / "asa_players.parquet")

    m["player_season_rows"] = int(len(xg))
    m["unique_players"] = int(xg["player_id"].nunique())
    m["seasons"] = sorted(int(s) for s in xg["season"].unique())
    m["player_profile_rows"] = int(len(players))

    # -- salary coverage, by season ----------------------------------------
    pop = xg[xg["minutes_played"] >= min_minutes]
    sal_ids = sal.groupby("season")["player_id"].apply(set).to_dict()
    salary_cov = {}
    for season, grp in pop.groupby("season"):
        ids = set(grp["player_id"])
        have = ids & sal_ids.get(season, set())
        salary_cov[int(season)] = len(have) / len(ids) if ids else 0.0
    m["salary_coverage_by_season"] = salary_cov
    m["population_by_season"] = {int(s): int(g["player_id"].nunique())
                                 for s, g in pop.groupby("season")}

    # -- missingness by position and by club -------------------------------
    m["missingness_by_position"] = {
        str(k): round(float(v), 4)
        for k, v in pop.groupby("general_position")["xgoals"].apply(
            lambda s: s.isna().mean()).items()
    }
    club_missing = pop.groupby("team_id")["minutes_played"].apply(lambda s: s.isna().mean())
    m["clubs_with_missing_minutes"] = int((club_missing > 0).sum())

    # -- Transfermarkt coverage --------------------------------------------
    idmap_path = processed / "player_identity_map.parquet"
    if cfg.overlay_enabled and idmap_path.exists():
        idmap = pd.read_parquet(idmap_path)
        tm = idmap[idmap["source"] == "transfermarkt"]
        matched_ids = set(tm.loc[tm["source_player_id"].notna(), "canonical_player_id"])

        pop_ids = set(idmap.loc[(idmap["source"] == "asa") & idmap["in_population"],
                                "canonical_player_id"])
        m["population_size"] = len(pop_ids)
        m["population_matched"] = len(pop_ids & matched_ids)
        m["population_unmatched"] = len(pop_ids - matched_ids)
        m["population_match_rate"] = (
            len(pop_ids & matched_ids) / len(pop_ids) if pop_ids else 0.0
        )
        m["match_method_counts"] = {
            str(k): int(v) for k, v in
            tm[tm["canonical_player_id"].isin(pop_ids)]["matching_method"]
            .value_counts().items()
        }
        m["no_match_reason_counts"] = {
            str(k): int(v) for k, v in
            tm[tm["canonical_player_id"].isin(pop_ids) & (tm["no_match_reason"] != "")]
            ["no_match_reason"].value_counts().items()
        }

        # Market-value coverage: share of each season's population holding a
        # valuation observed within that season.
        pv = pd.read_parquet(interim / "tm_player_valuations.parquet")
        tm_id_by_canon = tm.dropna(subset=["source_player_id"]).set_index(
            "canonical_player_id")["source_player_id"].to_dict()
        pv["year"] = pv["date"].dt.year
        pv_by_year = pv.groupby("year")["player_id"].apply(set).to_dict()

        cov = {}
        for season, grp in pop.groupby("season"):
            ids = set(grp["player_id"])
            tm_ids = {tm_id_by_canon[i] for i in ids if i in tm_id_by_canon}
            valued = tm_ids & pv_by_year.get(int(season), set())
            cov[int(season)] = len(valued) / len(ids) if ids else 0.0
        m["tm_coverage_by_season"] = cov

        # Transfer-fee coverage among MLS outbound moves.
        tr = pd.read_parquet(interim / "tm_transfers.parquet")
        clubs = pd.read_parquet(interim / "tm_clubs.parquet")
        mls_clubs = set(clubs.loc[
            clubs["domestic_competition_id"] == cfg.require(
                "sources", "transfermarkt", "mls_competition_id"), "club_id"])
        out = tr[tr["from_club_id"].isin(mls_clubs)
                 & (tr["transfer_date"].dt.year >= int(cfg.require("seasons", "panel_first")))]
        m["mls_outbound_transfers"] = int(len(out))
        m["mls_outbound_with_fee"] = int((out["transfer_fee"] > 0).sum())
        m["mls_outbound_fee_coverage"] = (
            float((out["transfer_fee"] > 0).mean()) if len(out) else 0.0
        )
        for th in (1_000_000, 3_000_000, 5_000_000, 10_000_000):
            m[f"mls_outbound_fee_ge_{th // 1_000_000}m"] = int((out["transfer_fee"] >= th).sum())
    else:
        m["overlay_enabled"] = False

    return m


# --------------------------------------------------------------------------
# report rendering
# --------------------------------------------------------------------------

def render_markdown(cfg: Config, rep: QualityReport) -> str:
    m = rep.metrics
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    status_icon = {PASS: "PASS", FAIL: "**FAIL**", WARN: "WARN", SKIP: "skip"}

    lines = [
        "# Data Quality Report",
        "",
        f"Generated: {now}",
        f"Snapshot (`as_of_date`): {cfg.as_of_date}",
        f"Market-value overlay: {'enabled' if cfg.overlay_enabled else 'DISABLED (ASA-only tier)'}",
        "",
        "Every figure below is computed from the interim tables. No illustrative values.",
        "",
        "## Check results",
        "",
        "| ID | Check | Severity | Status | Affected | Detail |",
        "| --- | --- | --- | --- | ---: | --- |",
    ]
    for r in rep.results:
        detail = r.detail.replace("|", "\\|")
        lines.append(
            f"| {r.id} | {r.name} | {r.severity} | {status_icon.get(r.status, r.status)} "
            f"| {r.n_affected} | {detail} |"
        )

    blocking = rep.blocking_failures
    lines += [
        "",
        (f"**{len(blocking)} blocking failure(s).**" if blocking
         else "**No blocking failures.**"),
        "",
        "## Dataset metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Player-season rows (ASA xgoals) | {m.get('player_season_rows', 0):,} |",
        f"| Unique players | {m.get('unique_players', 0):,} |",
        f"| Player profile rows | {m.get('player_profile_rows', 0):,} |",
        f"| Seasons covered | {min(m.get('seasons', [0]))}-{max(m.get('seasons', [0]))} |",
    ]
    if "population_size" in m:
        lines += [
            f"| Modelling population (>=500 min, panel years) | {m['population_size']:,} |",
            f"| … matched to Transfermarkt | {m['population_matched']:,} "
            f"({100 * m['population_match_rate']:.1f}%) |",
            f"| … unmatched (retained, flagged) | {m['population_unmatched']:,} |",
        ]

    lines += ["", "## Coverage by season", "",
              "| Season | Population (>=500 min) | Salary coverage | Market-value coverage |",
              "| --- | ---: | ---: | ---: |"]
    tm_cov = m.get("tm_coverage_by_season", {})
    for s in sorted(m.get("population_by_season", {})):
        sal_c = m["salary_coverage_by_season"].get(s, 0.0)
        tm_c = tm_cov.get(s)
        tm_str = f"{100 * tm_c:.0f}%" if tm_c is not None else "n/a"
        lines.append(f"| {s} | {m['population_by_season'][s]:,} | {100 * sal_c:.0f}% | {tm_str} |")

    if m.get("match_method_counts"):
        lines += ["", "## Entity resolution outcomes (modelling population)", "",
                  "| Method | Players |", "| --- | ---: |"]
        for k, v in sorted(m["match_method_counts"].items(), key=lambda t: -t[1]):
            lines.append(f"| {k} | {v:,} |")
        if m.get("no_match_reason_counts"):
            lines += ["", "| No-match reason | Players |", "| --- | ---: |"]
            for k, v in sorted(m["no_match_reason_counts"].items(), key=lambda t: -t[1]):
                lines.append(f"| {k} | {v:,} |")

    if "mls_outbound_transfers" in m:
        lines += ["", "## Transfer-fee coverage (MLS outbound, panel years onward)", "",
                  "| Metric | Value |", "| --- | ---: |",
                  f"| Outbound moves | {m['mls_outbound_transfers']:,} |",
                  f"| … with fee > 0 | {m['mls_outbound_with_fee']:,} "
                  f"({100 * m['mls_outbound_fee_coverage']:.0f}%) |"]
        for th in (1, 3, 5, 10):
            key = f"mls_outbound_fee_ge_{th}m"
            if key in m:
                lines.append(f"| … fee >= EUR {th}m | {m[key]:,} |")

    lines += ["", "---", "",
              "Regenerate with `python -m src.data.quality`.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------

def run(cfg: Config) -> QualityReport:
    interim = cfg.path("interim")
    processed = cfg.path("processed")
    rep = QualityReport(cfg)

    rep.metrics = compute_metrics(cfg, interim, processed)

    check_asa_truncation(cfg, rep)
    check_identifiers(interim, rep)
    check_plausibility(cfg, interim, rep)
    check_future_information(cfg, interim, rep)
    check_no_future_dates_anywhere(cfg, interim, rep)
    check_transfer_exclusions(cfg, interim, rep)
    check_transfers(cfg, interim, rep)
    check_club_consistency(cfg, interim, rep)
    check_position_consistency(interim, rep)
    check_suspicious_changes(interim, rep)
    check_transfermarkt_coverage(cfg, rep, rep.metrics)
    check_serialised_verdicts(cfg, rep)

    reports = cfg.path("reports")
    (reports / "data_quality.md").write_text(render_markdown(cfg, rep), encoding="utf-8")
    (reports / "data_quality.json").write_text(
        jsonio.dumps(
            {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
             "as_of_date": str(cfg.as_of_date),
             "overlay_enabled": cfg.overlay_enabled,
             "checks": [asdict(r) for r in rep.results],
             "metrics": rep.metrics},
            ),
        encoding="utf-8",
    )
    log.info("report written: %s", reports / "data_quality.md")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    rep = run(cfg)

    blocking = rep.blocking_failures
    if blocking:
        log.error("%d blocking data-quality failure(s):", len(blocking))
        for r in blocking:
            log.error("   %s %s -- %s", r.id, r.name, r.detail)
        raise SystemExit(1)
    log.info("data quality: no blocking failures")


if __name__ == "__main__":
    main()
