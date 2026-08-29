"""Reconcile ASA salary data against the raw MLSPA salary guides.

Phase 1 recorded an explicit assumption: *"ASA salary figures faithfully
reproduce MLSPA -- to be verified in Phase 2."* This module verifies it instead
of trusting it.

ASA is the salary path used by the pipeline because it delivers MLSPA figures
already joined to a stable ``player_id``, which removes a name-matching problem
that MLSPA cannot help with (its guides carry no IDs and no dates of birth).
That convenience is only worth having if the numbers are unaltered.

Method: for each release in the verification sample, parse the raw MLSPA guide
and compare base salary and guaranteed compensation player by player against
ASA's records for the same ``mlspa_release`` date. Names are matched within the
release only, so the comparison does not depend on the ASA-Transfermarkt
crosswalk.

The sample is deliberately small. MLSPA publishes CSV only for recent releases;
everything from 2007-2023 is PDF, and building a PDF parser to check a source we
have already decided not to use as primary would be effort spent in the wrong
place.

Usage:
    python -m src.data.verify_mlspa
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import pandas as pd
import requests

from src.utils.config import Config, load_config
from src.utils.logging import get_logger
from src.utils import jsonio
from src.utils.naming import normalize_name

log = get_logger(__name__)

# Tolerance for a value to count as agreeing. MLSPA publishes whole dollars;
# anything above rounding is a genuine disagreement worth seeing.
TOLERANCE_USD = 1.0


def _money(series: pd.Series) -> pd.Series:
    """Parse MLSPA currency strings such as ``"$88,025.00"`` into floats."""
    return pd.to_numeric(
        series.astype(str).str.replace(r"[$,\s]", "", regex=True),
        errors="coerce",
    )


def acquire_sample(cfg: Config) -> list[dict]:
    """Download the configured verification releases into ``data/raw/mlspa/``.

    These are explicitly enumerated URLs, not a crawl. MLSPA filenames are
    irregular and non-derivable, which is exactly why a scraper would be
    brittle -- see DATA_SOURCES.md section 3.
    """
    sample = cfg.get("sources", "mlspa", "verification_sample", default=[]) or []
    out_dir = cfg.path("raw") / "mlspa"
    out_dir.mkdir(parents=True, exist_ok=True)

    acquired = []
    for entry in sample:
        dest = out_dir / entry["filename"]
        if not dest.exists():
            log.info("downloading %s", entry["url"])
            r = requests.get(entry["url"], timeout=120,
                             headers={"User-Agent": "mls-player-arbitrage/0.2"})
            r.raise_for_status()
            dest.write_bytes(r.content)
        acquired.append({**entry, "path": dest})
        log.info("mlspa sample ready: %-44s %8d bytes",
                 entry["filename"], dest.stat().st_size)
    return acquired


def reconcile_one(cfg: Config, entry: dict, asa: pd.DataFrame) -> dict:
    """Compare one MLSPA release against ASA's records for the same release."""
    release = pd.Timestamp(entry["release_date"])
    guide = pd.read_csv(entry["path"])

    cols = {c.lower().strip(): c for c in guide.columns}

    def pick(*candidates: str) -> str | None:
        for c in candidates:
            if c in cols:
                return cols[c]
        return None

    first = pick("first name")
    last = pick("last name")
    # MLSPA column headings are not stable between releases: the 2026 Spring
    # guide uses "CY Guaranteed Comp (PA)" and "Club Name", the 2025 October
    # guide uses "Guaranteed Comp" and "Team Name". Aliases are listed rather
    # than inferred so an unrecognised heading fails loudly instead of matching
    # the wrong column.
    base_col = pick("pa base salary", "base salary",
                    "current annualized base salary", "annualized base salary")
    gc_col = pick("cy guaranteed comp (pa)", "guaranteed comp",
                  "guaranteed compensation",
                  "annualized average guaranteed compensation")

    if not all([first, last, base_col, gc_col]):
        return {"release": entry["release_date"], "status": "unparsed",
                "detail": f"unexpected columns: {list(guide.columns)}"}

    guide = guide.assign(
        norm_name=(guide[first].astype(str) + " " + guide[last].astype(str)).map(normalize_name),
        mlspa_base=_money(guide[base_col]),
        mlspa_gc=_money(guide[gc_col]),
    )

    asa_rel = asa[asa["mlspa_release"] == release]
    if asa_rel.empty:
        return {"release": entry["release_date"], "status": "no_asa_records",
                "detail": f"ASA holds no rows for release {release.date()}"}

    merged = guide.merge(
        asa_rel[["norm_name", "base_salary", "guaranteed_compensation"]],
        on="norm_name", how="left",
    )
    # Names duplicated within a release cannot be reconciled one-to-one.
    dup_names = merged["norm_name"].duplicated(keep=False)
    comparable = merged[~dup_names & merged["base_salary"].notna()]

    base_agree = (comparable["mlspa_base"] - comparable["base_salary"]).abs() <= TOLERANCE_USD
    gc_agree = (comparable["mlspa_gc"] - comparable["guaranteed_compensation"]).abs() <= TOLERANCE_USD

    mismatches = comparable[~(base_agree & gc_agree)][
        ["norm_name", "mlspa_base", "base_salary", "mlspa_gc", "guaranteed_compensation"]
    ].head(15)

    return {
        "release": entry["release_date"],
        "status": "compared",
        "mlspa_rows": int(len(guide)),
        "asa_rows": int(len(asa_rel)),
        "matched_by_name": int(len(comparable)),
        "unmatched_names": int(merged["base_salary"].isna().sum()),
        "duplicate_names_skipped": int(dup_names.sum()),
        "base_agreement_rate": float(base_agree.mean()) if len(comparable) else 0.0,
        "guaranteed_agreement_rate": float(gc_agree.mean()) if len(comparable) else 0.0,
        "both_agree_rate": float((base_agree & gc_agree).mean()) if len(comparable) else 0.0,
        "example_mismatches": mismatches.to_dict("records"),
    }


def render_report(results: list[dict], generated_at: str) -> str:
    lines = [
        "# MLSPA Salary Verification",
        "",
        f"Generated: {generated_at}",
        "",
        "Verifies the Phase 1 assumption that American Soccer Analysis reproduces",
        "MLSPA compensation figures without alteration. ASA is the pipeline's salary",
        "path because it carries a stable `player_id`; that shortcut is only",
        "defensible if the numbers match the union's own publication.",
        "",
        "Comparison is name-based within a single release, so it does not depend on",
        "the ASA-Transfermarkt crosswalk.",
        "",
        "| Release | MLSPA rows | ASA rows | Compared | Base agree | Guaranteed agree | Both agree |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        if r["status"] != "compared":
            lines.append(f"| {r['release']} | - | - | - | - | - | {r['status']} |")
            continue
        lines.append(
            f"| {r['release']} | {r['mlspa_rows']:,} | {r['asa_rows']:,} | "
            f"{r['matched_by_name']:,} | {100 * r['base_agreement_rate']:.1f}% | "
            f"{100 * r['guaranteed_agreement_rate']:.1f}% | "
            f"{100 * r['both_agree_rate']:.1f}% |"
        )

    compared = [r for r in results if r["status"] == "compared"]
    if compared:
        worst = min(r["both_agree_rate"] for r in compared)
        lines += ["", "## Verdict", ""]
        if worst >= 0.98:
            lines += [
                f"**Assumption holds.** Agreement is at least {100 * worst:.1f}% on every",
                "release in the sample. ASA reproduces MLSPA compensation figures faithfully,",
                "so using ASA as the salary path costs no fidelity while gaining a stable",
                "player identifier.",
            ]
        elif worst >= 0.90:
            lines += [
                f"**Assumption holds with caveats.** Lowest agreement is {100 * worst:.1f}%.",
                "Residual differences are most likely release-timing or mid-season roster",
                "movement rather than transformation. Examples are listed below and should be",
                "inspected before the salary features are finalised.",
            ]
        else:
            lines += [
                f"**Assumption does NOT hold.** Lowest agreement is {100 * worst:.1f}%.",
                "ASA salary figures diverge materially from the MLSPA publication. The salary",
                "path must be reconsidered before any compensation-based target is built.",
            ]

        for r in compared:
            if r["example_mismatches"]:
                lines += ["", f"### Disagreements, release {r['release']}", "",
                          "| Player | MLSPA base | ASA base | MLSPA guaranteed | ASA guaranteed |",
                          "| --- | ---: | ---: | ---: | ---: |"]
                for m in r["example_mismatches"]:
                    lines.append(
                        f"| {m['norm_name']} | {m['mlspa_base']:,.0f} | {m['base_salary']:,.0f} "
                        f"| {m['mlspa_gc']:,.0f} | {m['guaranteed_compensation']:,.0f} |"
                    )
            lines += ["",
                      f"Release {r['release']}: {r['unmatched_names']} MLSPA names had no ASA "
                      f"counterpart; {r['duplicate_names_skipped']} rows skipped as duplicate "
                      f"names within the release."]

    lines += ["", "---", "", "Regenerate with `python -m src.data.verify_mlspa`.", ""]
    return "\n".join(lines)


def run(cfg: Config) -> list[dict]:
    sample = acquire_sample(cfg)
    if not sample:
        log.warning("no MLSPA verification sample configured -- skipping")
        return []

    interim = cfg.path("interim")
    asa = pd.read_parquet(interim / "asa_player_salaries.parquet")
    players = pd.read_parquet(interim / "asa_players.parquet")[["player_id", "player_name"]]
    asa = asa.merge(players, on="player_id", how="left")
    asa["norm_name"] = asa["player_name"].map(normalize_name)

    results = [reconcile_one(cfg, e, asa) for e in sample]
    for r in results:
        if r["status"] == "compared":
            log.info("release %s: %d compared, both-agree %.1f%%",
                     r["release"], r["matched_by_name"], 100 * r["both_agree_rate"])
        else:
            log.warning("release %s: %s -- %s", r["release"], r["status"], r.get("detail", ""))

    generated_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    reports = cfg.path("reports")
    (reports / "mlspa_verification.md").write_text(
        render_report(results, generated_at), encoding="utf-8")
    (reports / "mlspa_verification.json").write_text(
        jsonio.dumps({"generated_at": generated_at, "results": results},
                   ), encoding="utf-8")
    log.info("wrote %s", reports / "mlspa_verification.md")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    run(load_config(a.config))


if __name__ == "__main__":
    main()
