"""Sampled human review of the non-exact identity matches.

Phase 2 reported a 69.8% population match rate but could not say how much of it
was *correct*: 65.9% came from exact name + DOB agreement with zero ambiguity,
while the remaining 3.9% (T2 token, T3 fuzzy, T4 name-only) were auto-accepted
on weaker evidence and flagged for review. An unmeasured error rate in that tail
is an unmeasured error rate in every downstream market-value figure.

This module does three things:

1. **Assembles a review packet** -- for each non-exact match, every piece of
   corroborating evidence available on both sides (name, date of birth,
   nationality, position, height) plus the similarity score that produced the
   match. Enough to adjudicate a pair without leaving the repository.
2. **Draws a reproducible sample.** Seeded from ``project.random_seed``, so the
   sample reviewed is the sample anyone else re-drawing would get.
3. **Scores the adjudications** in ``data/external/identity_review_adjudications.csv``
   and reports a sampled error rate with a Wilson interval, propagated into a
   corrected match rate.

A full review of all 632 flagged records was not attempted and is not claimed.
What is claimed is a measured error rate on a sample of the auto-accepted tail,
with the interval that sample size supports.

Usage:
    python -m src.data.identity_review --emit-packet   # build the review packet
    python -m src.data.identity_review                 # score adjudications
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path

import pandas as pd

from src.data.identity import build_identity_map
from src.utils.config import Config, load_config
from src.utils.logging import get_logger
from src.utils.naming import name_similarity, normalize_name, significant_tokens

log = get_logger(__name__)

# Tiers that were auto-accepted on evidence weaker than exact name + DOB.
# These are what the review measures. `no_match` rows are a coverage question,
# already answered in Phase 2's survivorship analysis, and are out of scope here.
REVIEWABLE_METHODS = ("token_name_dob", "fuzzy_name_dob", "name_only_unique")

ADJUDICATION_FILE = "identity_review_adjudications.csv"

# Verdicts a reviewer may record. `unclear` is deliberately available: forcing a
# binary call on genuinely ambiguous evidence would manufacture precision.
VERDICTS = ("correct", "incorrect", "unclear")


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Used instead of the normal approximation because the samples here are small
    and the proportions are near a boundary, which is exactly where the normal
    interval misbehaves (and can run outside [0, 1]).
    """
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    d = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / d
    half = (z / d) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (max(0.0, centre - half), min(1.0, centre + half))


# --------------------------------------------------------------------------
# packet
# --------------------------------------------------------------------------

def build_packet(cfg: Config) -> pd.DataFrame:
    """Assemble every non-exact match with its corroborating evidence."""
    interim = cfg.path("interim")
    processed = cfg.path("processed")

    # Rebuilt from the matcher rather than read from the persisted map: the
    # persisted map has already had rejections applied, so reading it would
    # hide exactly the rows this review is measuring.
    idmap = build_identity_map(cfg)
    asa = pd.read_parquet(interim / "asa_players.parquet")
    tm = pd.read_parquet(interim / "tm_players.parquet")

    rows = idmap[(idmap["source"] == "transfermarkt")
                 & idmap["in_population"]
                 & idmap["matching_method"].isin(REVIEWABLE_METHODS)].copy()

    asa_i = asa.set_index("player_id")
    tm_i = tm.set_index("player_id")
    min_token_len = int(cfg.require("entity_resolution", "min_significant_token_len"))

    recs = []
    for r in rows.itertuples(index=False):
        a = asa_i.loc[r.canonical_player_id]
        t = tm_i.loc[str(r.source_player_id)]
        na, nt = normalize_name(str(a["player_name"])), normalize_name(str(t["name"]))
        recs.append({
            "canonical_player_id": r.canonical_player_id,
            "tm_player_id": r.source_player_id,
            "matching_method": r.matching_method,
            "confidence": r.confidence,
            "asa_name": a["player_name"],
            "tm_name": t["name"],
            "asa_birth_date": (a["birth_date"].date()
                               if pd.notna(a["birth_date"]) else None),
            "tm_date_of_birth": (t["date_of_birth"].date()
                                 if pd.notna(t["date_of_birth"]) else None),
            "dob_agrees": bool(pd.notna(a["birth_date"]) and pd.notna(t["date_of_birth"])
                               and a["birth_date"].date() == t["date_of_birth"].date()),
            "asa_nationality": a.get("nationality"),
            "tm_citizenship": t.get("country_of_citizenship"),
            "asa_position": a.get("primary_general_position"),
            "tm_sub_position": t.get("sub_position"),
            "asa_height_cm": a.get("height_cm"),
            "tm_height_cm": t.get("height_in_cm"),
            "name_similarity": round(name_similarity(na, nt), 3),
            "shared_tokens": ",".join(sorted(
                significant_tokens(na, min_token_len)
                & significant_tokens(nt, min_token_len))),
        })
    packet = pd.DataFrame(recs).sort_values(
        ["matching_method", "name_similarity"]).reset_index(drop=True)
    log.info("review packet: %d non-exact matches (%s)",
             len(packet), dict(packet["matching_method"].value_counts()))
    return packet


def draw_sample(cfg: Config, packet: pd.DataFrame, size: int) -> pd.DataFrame:
    """Reproducible stratified sample, proportional across matching methods.

    Stratifying matters because the tiers are wildly different sizes and
    different in kind: a simple random draw from 73 records would routinely
    miss the 8-record fuzzy tier entirely, which is the tier most likely to be
    wrong.
    """
    seed = int(cfg.require("project", "random_seed"))
    if size >= len(packet):
        return packet.assign(sampled=True)
    parts = []
    for method, grp in packet.groupby("matching_method"):
        # Ceiling allocation, so a small stratum still contributes at least one.
        n = max(1, round(size * len(grp) / len(packet)))
        parts.append(grp.sample(n=min(n, len(grp)), random_state=seed))
    return pd.concat(parts).sort_values(
        ["matching_method", "name_similarity"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

def score(cfg: Config, packet: pd.DataFrame, adjudications: pd.DataFrame) -> dict:
    """Turn recorded verdicts into an error rate and a corrected match rate.

    Three quantities are kept distinct, because conflating them is how a
    "measured" figure quietly becomes an estimated one:

    * **as matched** -- what the automated tiers produced. The 69.8% Phase 2
      headline.
    * **after adjudication** -- the same map with the reviewer's rejections
      applied. Lower, and *observed*: those pairs were checked and are wrong.
    * **corrected estimate** -- the above, less the errors expected to remain in
      the part of the tier nobody reviewed. Estimated, and labelled as such.
    """
    tm_pop = packet  # one row per non-exact match, in-population, pre-adjudication
    idmap = pd.read_parquet(cfg.path("processed") / "player_identity_map.parquet")
    population = int(((idmap["source"] == "asa") & idmap["in_population"]).sum())

    tm_rows = idmap[(idmap["source"] == "transfermarkt") & idmap["in_population"]]
    matched_after = int(tm_rows["source_player_id"].notna().sum())
    exact = int((tm_rows["matching_method"] == "exact_name_dob").sum())
    non_exact = int(len(tm_pop))
    matched_before = matched_after + int(
        (tm_rows["no_match_reason"] == "manual_review_rejected").sum())

    merged = packet.merge(
        adjudications[["canonical_player_id", "verdict", "reviewer_note"]],
        on="canonical_player_id", how="inner")
    bad = merged[merged["verdict"] == "incorrect"]
    good = merged[merged["verdict"] == "correct"]
    unclear = merged[merged["verdict"] == "unclear"]

    n_reviewed = int(len(merged))
    n_decided = int(len(good) + len(bad))
    err = (len(bad) / n_decided) if n_decided else 0.0
    lo, hi = wilson_interval(len(bad), n_decided)

    # Stratified, because the sample was stratified and the tiers differ by more
    # than an order of magnitude in error rate. A single pooled rate applied to
    # all of them would understate the damage in the small weak tiers and
    # overstate it in the large strong one.
    by_method = {}
    residual = residual_lo = residual_hi = 0.0
    for method, size in packet["matching_method"].value_counts().items():
        grp = merged[merged["matching_method"] == method]
        decided = grp[grp["verdict"].isin(("correct", "incorrect"))]
        n_bad = int((decided["verdict"] == "incorrect").sum())
        rate = n_bad / len(decided) if len(decided) else 0.0
        m_lo, m_hi = wilson_interval(n_bad, len(decided))
        unreviewed = int(size) - int(len(grp))
        by_method[str(method)] = {
            "population_size": int(size),
            "reviewed": int(len(grp)),
            "decided": int(len(decided)),
            "incorrect": n_bad,
            "error_rate": round(rate, 4) if len(decided) else None,
            "error_rate_ci95": [round(m_lo, 4), round(m_hi, 4)],
            "unreviewed": unreviewed,
            "expected_incorrect_unreviewed": round(unreviewed * rate, 1),
        }
        residual += unreviewed * rate
        residual_lo += unreviewed * m_lo
        residual_hi += unreviewed * m_hi

    corrected = (matched_after - residual) / population if population else 0.0
    corrected_lo = (matched_after - residual_hi) / population if population else 0.0
    corrected_hi = (matched_after - residual_lo) / population if population else 0.0

    return {
        "population": population,
        "matched_as_matched": matched_before,
        "match_rate_as_matched": round(matched_before / population, 4) if population else 0.0,
        "matched_after_adjudication": matched_after,
        "match_rate_after_adjudication": round(matched_after / population, 4) if population else 0.0,
        "exact_matches": exact,
        "non_exact_matches": non_exact,
        "reviewed": n_reviewed,
        "review_coverage_of_non_exact": round(n_reviewed / non_exact, 4) if non_exact else 0.0,
        "decided": n_decided,
        "correct": int(len(good)),
        "incorrect": int(len(bad)),
        "unclear": int(len(unclear)),
        "sampled_error_rate": round(err, 4),
        "sampled_error_rate_ci95": [round(lo, 4), round(hi, 4)],
        "by_method": by_method,
        "expected_incorrect_remaining": round(residual, 1),
        "expected_incorrect_remaining_ci95": [round(residual_lo, 1), round(residual_hi, 1)],
        "corrected_match_rate": round(corrected, 4),
        "corrected_match_rate_ci95": [round(corrected_lo, 4), round(corrected_hi, 4)],
        "incorrect_examples": bad[["asa_name", "tm_name", "matching_method",
                                   "name_similarity", "reviewer_note"]].to_dict("records"),
        "unclear_examples": unclear[["asa_name", "tm_name", "matching_method",
                                     "name_similarity", "reviewer_note"]].to_dict("records"),
    }


def render(cfg: Config, res: dict) -> str:
    L = [
        "# Identity Review — Sampled Audit of Non-Exact Matches",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}",
        "",
        "Phase 2 reported a **69.8%** population match rate but could not say how "
        "much of it was correct. That figure mixes exact name + date-of-birth "
        "agreements — shown in Phase 2 to carry zero ambiguity across the whole "
        "population — with a smaller tail auto-accepted on weaker evidence. This "
        "audit measures the error rate in that tail, so the headline number "
        "carries a confidence rather than an assumption.",
        "",
        "**Scope.** A sample of the non-exact tier only. Nothing is claimed about "
        "the non-matching records: Phase 2 established those are a coverage "
        "property of the redistribution (86.2% of the largest bucket are "
        "unrelated people sharing a birth date), not a matching failure. A full "
        "review of all flagged records was not attempted and is not claimed.",
        "",
        "## Population",
        "",
        "| Quantity | Value |",
        "| --- | ---: |",
        f"| Modelling population (≥500 min, 2015–2025) | {res['population']:,} |",
        f"| Matched as the tiers produced it | {res['matched_as_matched']:,} "
        f"({100 * res['match_rate_as_matched']:.1f}%) |",
        f"| … exact name + DOB (not sampled) | {res['exact_matches']:,} |",
        f"| … non-exact, auto-accepted — the audit population | {res['non_exact_matches']:,} |",
        f"| Sampled and adjudicated | {res['reviewed']:,} "
        f"({100 * res['review_coverage_of_non_exact']:.0f}% of the tier) |",
        "",
        "## Result",
        "",
        "| Verdict | n |",
        "| --- | ---: |",
        f"| Correct | {res['correct']} |",
        f"| Incorrect | {res['incorrect']} |",
        f"| Unclear (excluded from the rate) | {res['unclear']} |",
        "",
        f"**Sampled error rate: {100 * res['sampled_error_rate']:.1f}%** "
        f"({res['incorrect']}/{res['decided']} decided), 95% Wilson interval "
        f"[{100 * res['sampled_error_rate_ci95'][0]:.1f}%, "
        f"{100 * res['sampled_error_rate_ci95'][1]:.1f}%].",
        "",
        "### By matching tier",
        "",
        "The tiers are not equally trustworthy, and the difference is large "
        "enough to be a finding in its own right rather than a detail.",
        "",
        "| Tier | In population | Reviewed | Incorrect | Error rate | 95% interval | Unreviewed | Expected wrong among them |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for method, m in sorted(res["by_method"].items(),
                            key=lambda kv: -(kv[1]["error_rate"] or 0)):
        rate = "—" if m["error_rate"] is None else f"{100 * m['error_rate']:.1f}%"
        ci = f"{100 * m['error_rate_ci95'][0]:.0f}%–{100 * m['error_rate_ci95'][1]:.0f}%"
        L.append(f"| `{method}` | {m['population_size']} | {m['reviewed']} | "
                 f"{m['incorrect']} | {rate} | {ci} | {m['unreviewed']} | "
                 f"{m['expected_incorrect_unreviewed']} |")

    L += [
        "",
        "## Effect on the headline match rate",
        "",
        "Three distinct quantities, kept apart on purpose.",
        "",
        "| Quantity | Value | Status |",
        "| --- | ---: | --- |",
        f"| Match rate as the tiers produced it | {100 * res['match_rate_as_matched']:.1f}% | observed |",
        f"| After the reviewer's rejections were applied | "
        f"{100 * res['match_rate_after_adjudication']:.1f}% | observed |",
        f"| Less the errors expected to remain unreviewed "
        f"({res['expected_incorrect_remaining']}) | "
        f"**{100 * res['corrected_match_rate']:.1f}%** | estimated |",
        f"| 95% interval on the estimate | "
        f"{100 * res['corrected_match_rate_ci95'][0]:.1f}%–"
        f"{100 * res['corrected_match_rate_ci95'][1]:.1f}% | estimated |",
        "",
        "Rejected matches are not merely reported. They are demoted to "
        "`no_match` with reason `manual_review_rejected` when the identity map "
        "is rebuilt, so the error the review found is corrected in the artifact "
        "every downstream phase reads.",
        "",
    ]
    if res["incorrect_examples"]:
        L += ["### Matches judged incorrect", "",
              "| ASA | Transfermarkt | Tier | Similarity | Reviewer note |",
              "| --- | --- | --- | ---: | --- |"]
        for e in res["incorrect_examples"]:
            L.append(f"| {e['asa_name']} | {e['tm_name']} | `{e['matching_method']}` | "
                     f"{e['name_similarity']} | {e['reviewer_note']} |")
        L.append("")
    if res["unclear_examples"]:
        L += ["### Matches judged unclear", "",
              "| ASA | Transfermarkt | Tier | Similarity | Reviewer note |",
              "| --- | --- | --- | ---: | --- |"]
        for e in res["unclear_examples"]:
            L.append(f"| {e['asa_name']} | {e['tm_name']} | `{e['matching_method']}` | "
                     f"{e['name_similarity']} | {e['reviewer_note']} |")
        L.append("")

    L += [
        "---",
        "",
        "Adjudications are version-controlled in "
        f"`data/external/{ADJUDICATION_FILE}` — a human produced them, so they "
        "are an input, not a regenerable output. The review packet and the "
        "seeded sample are rebuilt with "
        "`python -m src.data.identity_review --emit-packet`.",
        "",
    ]
    return "\n".join(L)

# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--emit-packet", action="store_true",
                    help="write the review packet and seeded sample, then stop")
    ap.add_argument("--sample-size", type=int, default=40)
    a = ap.parse_args()
    cfg = load_config(a.config)

    if not cfg.overlay_enabled:
        log.warning("overlay disabled -- no Transfermarkt matches to review")
        return

    packet = build_packet(cfg)
    external = cfg.path("external")

    if a.emit_packet:
        sample = draw_sample(cfg, packet, a.sample_size)
        packet.to_csv(external / "identity_review_packet.csv",
                      index=False, encoding="utf-8")
        template = sample.copy()
        template["verdict"] = ""
        template["reviewer_note"] = ""
        template.to_csv(external / "identity_review_sample_template.csv",
                        index=False, encoding="utf-8")
        log.info("wrote review packet (%d) and sample template (%d) to %s",
                 len(packet), len(sample), external)
        return

    adj_path = external / ADJUDICATION_FILE
    if not adj_path.exists():
        raise SystemExit(
            f"no adjudications at {adj_path} -- run with --emit-packet, review "
            f"the sample, and save the completed file there")
    adjudications = pd.read_csv(adj_path)
    bad_verdicts = set(adjudications["verdict"]) - set(VERDICTS)
    if bad_verdicts:
        raise SystemExit(f"unrecognised verdict(s): {sorted(bad_verdicts)}")

    res = score(cfg, packet, adjudications)
    reports = cfg.path("reports")
    (reports / "identity_review.md").write_text(render(cfg, res), encoding="utf-8")
    (reports / "identity_review.json").write_text(
        json.dumps(res, indent=2, default=str), encoding="utf-8")
    log.info("sampled error rate %.1f%% (%d/%d decided); %.1f%% as matched -> "
             "%.1f%% after adjudication -> %.1f%% corrected [%.1f%%, %.1f%%]",
             100 * res["sampled_error_rate"], res["incorrect"], res["decided"],
             100 * res["match_rate_as_matched"],
             100 * res["match_rate_after_adjudication"],
             100 * res["corrected_match_rate"],
             100 * res["corrected_match_rate_ci95"][0],
             100 * res["corrected_match_rate_ci95"][1])


if __name__ == "__main__":
    main()
