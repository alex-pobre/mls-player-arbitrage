"""Sampled human review of the non-exact identity matches, and the accept policy it set.

Phase 2 reported a 69.8% population match rate but could not say how much of it
was *correct*: 65.9% came from exact name + DOB agreement with zero ambiguity,
while the remainder was accepted on weaker evidence and flagged for review. An
unmeasured error rate in that tail is an unmeasured error rate in every
downstream market-value figure.

The review measured it, and the answer was not uniform. **A single pooled error
rate is the wrong summary of this map** -- it understates the damage in the small
weak tiers and overstates it in the large strong one, and it tells a reader
nothing about the confidence attaching to the row in front of them. Everything
here is reported per tier for that reason.

What the measurement bought:

* the fuzzy and name-only tiers no longer merge -- they propose;
* the token tier requires a shared *surname*, because every error it made shared
  only a given name.

Both are checked here against the adjudications, and both are reported as an
effect on the headline match rate that this module recomputes under each policy
rather than quoting.

This module:

1. **Assembles a review packet** -- for each non-exact candidate (merged or
   merely proposed), every piece of corroborating evidence available on both
   sides (name, date of birth, nationality, position, height) plus the
   similarity score that produced it.
2. **Draws a reproducible sample.** Seeded from ``project.random_seed``.
3. **Scores the adjudications** in ``data/external/identity_review_adjudications.csv``,
   reports per-tier error rates with Wilson intervals, and propagates them into
   a corrected match rate.

A full review of all flagged records was not attempted and is not claimed. What
is claimed is a measured error rate per tier on a sample of the non-exact tail,
with the interval that sample size supports.

Usage:
    python -m src.data.identity_review --emit-packet   # build the review packet
    python -m src.data.identity_review                 # score adjudications
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
from pathlib import Path

import pandas as pd

from src.data.identity import ACCEPTED_AUTO, build_identity_map
from src.utils.config import Config, load_config
from src.utils.logging import get_logger
from src.utils import jsonio
from src.utils.naming import (
    name_similarity,
    normalize_name,
    significant_tokens,
    surname_tokens,
)

log = get_logger(__name__)

# Tiers resting on evidence weaker than exact name + DOB -- whether the policy
# merges them or only proposes them. These are what the review measures.
# `no_match` rows are a coverage question, already answered in Phase 2's
# survivorship analysis, and are out of scope here.
REVIEWABLE_METHODS = (
    "name_order_dob",
    "token_name_dob",
    "given_name_only_dob",
    "fuzzy_name_dob",
    "name_only_unique",
)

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

def build_packet(cfg: Config, idmap: pd.DataFrame | None = None) -> pd.DataFrame:
    """Assemble every non-exact candidate with its corroborating evidence.

    Includes candidates the accept policy *withheld* as well as those it merged.
    A withheld candidate is the evidence the policy rests on -- dropping it from
    the packet would make the weak tiers unmeasurable and the policy unfalsifiable.

    Built from the matcher rather than read from the persisted map: the persisted
    map has already had human verdicts applied, so reading it would hide exactly
    the rows this review measures.
    """
    interim = cfg.path("interim")

    if idmap is None:
        idmap = build_identity_map(cfg)
    asa = pd.read_parquet(interim / "asa_players.parquet")
    tm = pd.read_parquet(interim / "tm_players.parquet")

    rows = idmap[(idmap["source"] == "transfermarkt") & idmap["in_population"]].copy()
    # One column for "which tier produced this candidate", whichever side of the
    # accept policy it fell.
    rows["tier"] = rows["matching_method"].where(
        rows["source_player_id"].notna(), rows["proposed_method"])
    rows["tm_id"] = rows["source_player_id"].fillna(rows["proposed_source_player_id"])
    rows["merged"] = rows["source_player_id"].notna()
    rows = rows[rows["tier"].isin(REVIEWABLE_METHODS) & rows["tm_id"].notna()]

    asa_i = asa.set_index("player_id")
    tm_i = tm.set_index("player_id")
    min_token_len = int(cfg.require("entity_resolution", "min_significant_token_len"))

    recs = []
    for r in rows.itertuples(index=False):
        a = asa_i.loc[r.canonical_player_id]
        t = tm_i.loc[str(r.tm_id)]
        na, nt = normalize_name(str(a["player_name"])), normalize_name(str(t["name"]))
        recs.append({
            "canonical_player_id": r.canonical_player_id,
            "tm_player_id": r.tm_id,
            "matching_method": r.tier,
            "merged_by_policy": bool(r.merged),
            "confidence": r.confidence if r.merged else r.proposed_confidence,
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
            "shared_surnames": ",".join(sorted(
                surname_tokens(na, min_token_len) & surname_tokens(nt, min_token_len))),
        })
    packet = pd.DataFrame(recs).sort_values(
        ["matching_method", "name_similarity"]).reset_index(drop=True)
    log.info("review packet: %d non-exact candidates (%s)",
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

def match_rate_under(cfg: Config, *, accept: list[str], require_surname: bool) -> dict:
    """Population match rate the matcher produces under a stated policy.

    Used to put a number on what the Phase 4 policy change cost, by running the
    previous rule rather than quoting the review that recommended replacing it.
    Human verdicts are deliberately NOT applied: this is what the automation
    does on its own.
    """
    raw = copy.deepcopy(cfg.raw)
    raw["entity_resolution"]["auto_accept_methods"] = accept
    raw["entity_resolution"]["require_shared_surname_for_token_tier"] = require_surname
    idmap = build_identity_map(Config(raw=raw, source_path=cfg.source_path))

    asa = idmap[(idmap["source"] == "asa") & idmap["in_population"]]
    tm = idmap[(idmap["source"] == "transfermarkt") & idmap["in_population"]]
    matched = int(tm["source_player_id"].notna().sum())
    pop = int(len(asa))
    return {
        "population": pop,
        "matched": matched,
        "match_rate": round(matched / pop, 4) if pop else 0.0,
        "by_method": {str(k): int(v) for k, v in
                      tm.loc[tm["source_player_id"].notna(), "matching_method"]
                      .value_counts().items()},
        "accept_methods": list(accept),
        "require_shared_surname": require_surname,
    }


def score(cfg: Config, pre: pd.DataFrame, packet: pd.DataFrame,
          adjudications: pd.DataFrame) -> dict:
    """Turn recorded verdicts into per-tier error rates and a corrected match rate.

    Four quantities are kept distinct, because conflating them is how a
    "measured" figure quietly becomes an estimated one:

    * **as merged** -- what the accept policy merged, before any human verdict.
      Observed.
    * **after adjudication** -- the same map with rejections removed and
      confirmed proposals promoted. Observed.
    * **corrected estimate** -- the above, less the errors expected to remain in
      the merged rows nobody reviewed. Estimated, and labelled as such.
    * **under the previous policy** -- what the pre-Phase-4 rules produced on the
      same data, so the cost of the change is a measurement.

    Error rates are reported per tier and never pooled. Withheld tiers get a rate
    too -- it is the evidence for withholding them -- but they contribute nothing
    to the match rate, so they carry no residual.
    """
    idmap = pd.read_parquet(cfg.path("processed") / "player_identity_map.parquet")
    population = int(((idmap["source"] == "asa") & idmap["in_population"]).sum())

    tm_post = idmap[(idmap["source"] == "transfermarkt") & idmap["in_population"]]
    tm_pre = pre[(pre["source"] == "transfermarkt") & pre["in_population"]]
    matched_after = int(tm_post["source_player_id"].notna().sum())
    matched_before = int(tm_pre["source_player_id"].notna().sum())
    exact = int((tm_pre["matching_method"] == "exact_name_dob").sum())

    merged_tiers = set(cfg.require("entity_resolution", "auto_accept_methods"))

    seen = packet.merge(
        adjudications[["canonical_player_id", "verdict", "reviewer_note"]],
        on="canonical_player_id", how="inner")
    bad = seen[seen["verdict"] == "incorrect"]
    good = seen[seen["verdict"] == "correct"]
    unclear = seen[seen["verdict"] == "unclear"]

    by_method = {}
    residual = residual_lo = residual_hi = 0.0
    for method, size in packet["matching_method"].value_counts().items():
        grp = seen[seen["matching_method"] == method]
        decided = grp[grp["verdict"].isin(("correct", "incorrect"))]
        n_bad = int((decided["verdict"] == "incorrect").sum())
        rate = n_bad / len(decided) if len(decided) else 0.0
        m_lo, m_hi = wilson_interval(n_bad, len(decided))
        unreviewed = int(size) - int(len(grp))
        is_merged = method in merged_tiers
        by_method[str(method)] = {
            "merged_by_policy": is_merged,
            "candidates": int(size),
            "reviewed": int(len(grp)),
            "decided": int(len(decided)),
            "incorrect": n_bad,
            "error_rate": round(rate, 4) if len(decided) else None,
            "error_rate_ci95": [round(m_lo, 4), round(m_hi, 4)],
            "unreviewed": unreviewed,
            "expected_incorrect_unreviewed": (
                round(unreviewed * rate, 1) if is_merged else None),
        }
        # Only merged tiers are in the match rate, so only they carry a residual.
        if is_merged:
            residual += unreviewed * rate
            residual_lo += unreviewed * m_lo
            residual_hi += unreviewed * m_hi

    corrected = (matched_after - residual) / population if population else 0.0
    corrected_lo = (matched_after - residual_hi) / population if population else 0.0
    corrected_hi = (matched_after - residual_lo) / population if population else 0.0

    # What the policy achieves on its own, with every human verdict withheld --
    # the question a reader of a fresh clone with no adjudications will have.
    decided_all = seen[seen["verdict"].isin(("correct", "incorrect"))]
    wrong = decided_all["verdict"] == "incorrect"
    withheld = ~decided_all["merged_by_policy"]

    return {
        "population": population,
        "matched_as_merged": matched_before,
        "match_rate_as_merged": round(matched_before / population, 4) if population else 0.0,
        "matched_after_adjudication": matched_after,
        "match_rate_after_adjudication": round(matched_after / population, 4) if population else 0.0,
        "exact_matches": exact,
        "non_exact_candidates": int(len(packet)),
        "non_exact_merged": int(packet["merged_by_policy"].sum()),
        "non_exact_withheld": int((~packet["merged_by_policy"]).sum()),
        "reviewed": int(len(seen)),
        "review_coverage_of_non_exact": (
            round(len(seen) / len(packet), 4) if len(packet) else 0.0),
        "decided": int(len(good) + len(bad)),
        "correct": int(len(good)),
        "incorrect": int(len(bad)),
        "unclear": int(len(unclear)),
        "by_method": by_method,
        "policy_vs_review": {
            "known_incorrect": int(wrong.sum()),
            "known_incorrect_withheld_by_policy": int((wrong & withheld).sum()),
            "known_correct": int((~wrong).sum()),
            "known_correct_merged_by_policy": int((~wrong & ~withheld).sum()),
        },
        "expected_incorrect_remaining": round(residual, 1),
        "expected_incorrect_remaining_ci95": [round(residual_lo, 1), round(residual_hi, 1)],
        "corrected_match_rate": round(corrected, 4),
        "corrected_match_rate_ci95": [round(corrected_lo, 4), round(corrected_hi, 4)],
        "previous_policy": match_rate_under(
            cfg,
            accept=["exact_name_dob", "name_order_dob", "token_name_dob",
                    "given_name_only_dob", "fuzzy_name_dob", "name_only_unique"],
            require_surname=False),
        "current_policy": match_rate_under(
            cfg,
            accept=sorted(merged_tiers),
            require_surname=bool(cfg.require(
                "entity_resolution", "require_shared_surname_for_token_tier"))),
        "incorrect_examples": bad[["asa_name", "tm_name", "matching_method",
                                   "merged_by_policy", "name_similarity",
                                   "reviewer_note"]].to_dict("records"),
        "unclear_examples": unclear[["asa_name", "tm_name", "matching_method",
                                     "merged_by_policy", "name_similarity",
                                     "reviewer_note"]].to_dict("records"),
    }


def render(cfg: Config, res: dict) -> str:
    prev, cur = res["previous_policy"], res["current_policy"]
    pv = res["policy_vs_review"]
    L = [
        "# Identity Review — Per-Tier Error Rates and the Accept Policy They Set",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}",
        "",
        "Phase 2 reported a **69.8%** population match rate but could not say how "
        "much of it was correct. That figure mixed exact name + date-of-birth "
        "agreements — shown in Phase 2 to carry zero ambiguity across the whole "
        "population — with a tail accepted on weaker evidence. This audit measures "
        "the error rate in that tail and, since Phase 4, sets the rule for which "
        "tiers are allowed to merge at all.",
        "",
        "**Read the per-tier table, not a pooled rate.** The tiers differ by more "
        "than an order of magnitude in error rate. A single pooled figure — the "
        "17.5% first reported — understates the damage in the small weak tiers, "
        "overstates it in the large strong one, and tells you nothing about the "
        "confidence attaching to the row in front of you.",
        "",
        "**Scope.** The non-exact tier only. Nothing is claimed about the "
        "non-matching records: Phase 2 established those are a coverage property "
        "of the redistribution (86.2% of the largest bucket are unrelated people "
        "sharing a birth date), not a matching failure. A full review of all "
        "flagged records was not attempted and is not claimed.",
        "",
        "## Population",
        "",
        "| Quantity | Value |",
        "| --- | ---: |",
        f"| Modelling population (≥500 min, 2015–2025) | {res['population']:,} |",
        f"| Merged by the accept policy, before any human verdict | "
        f"{res['matched_as_merged']:,} ({100 * res['match_rate_as_merged']:.1f}%) |",
        f"| … exact name + DOB (not sampled) | {res['exact_matches']:,} |",
        f"| … non-exact candidates — the audit population | {res['non_exact_candidates']:,} |",
        f"| … … of which merged | {res['non_exact_merged']:,} |",
        f"| … … of which withheld as proposals | {res['non_exact_withheld']:,} |",
        f"| Sampled and adjudicated | {res['reviewed']:,} "
        f"({100 * res['review_coverage_of_non_exact']:.0f}% of the tier) |",
        "",
        "## Verdicts",
        "",
        "| Verdict | n |",
        "| --- | ---: |",
        f"| Correct | {res['correct']} |",
        f"| Incorrect | {res['incorrect']} |",
        f"| Unclear (excluded from every rate) | {res['unclear']} |",
        "",
        "## Error rate by matching tier",
        "",
        "This table is the finding. `merged` says whether the tier enters the "
        "identity map on its own evidence; a withheld tier records its candidate "
        "in the `proposed_*` columns and waits for a human.",
        "",
        "| Tier | Merged | Candidates | Reviewed | Incorrect | Error rate | 95% Wilson | Unreviewed | Expected wrong among them |",
        "| --- | :---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for method, m in sorted(res["by_method"].items(),
                            key=lambda kv: -(kv[1]["error_rate"] or 0)):
        rate = "—" if m["error_rate"] is None else f"{100 * m['error_rate']:.1f}%"
        ci = ("—" if m["error_rate"] is None else
              f"{100 * m['error_rate_ci95'][0]:.0f}%–{100 * m['error_rate_ci95'][1]:.0f}%")
        exp = ("n/a — not in the match rate" if m["expected_incorrect_unreviewed"] is None
               else f"{m['expected_incorrect_unreviewed']}")
        L.append(f"| `{method}` | {'yes' if m['merged_by_policy'] else 'no'} | "
                 f"{m['candidates']} | {m['reviewed']} | {m['incorrect']} | {rate} | "
                 f"{ci} | {m['unreviewed']} | {exp} |")

    L += [
        "",
        "### What the rates bought",
        "",
        "Two rules follow from the table, and both are enforced in "
        "`config/config.yaml` rather than buried in code:",
        "",
        "1. **`fuzzy_name_dob` and `name_only_unique` propose; they do not merge.** "
        "At those rates they are not coverage. The players they contributed are a "
        "smaller loss than the wrong merges they carried.",
        "2. **`token_name_dob` requires a shared *surname*.** Every one of its "
        "errors shared only a given name — David Mateos/David Luiz, Jordy "
        "Delem/Jordy Kamba Kalonga, Jeffrey Gal/Jeffrey Ket — while every correct "
        "one shared a surname. Candidates sharing only a given name are now their "
        "own tier, `given_name_only_dob`, withheld and visible rather than "
        "disguised as a token match.",
        "",
        "A positional surname rule would have rejected correct matches on East "
        "Asian names, which ASA writes surname-first and the redistribution writes "
        "surname-last. Those are recognised as `name_order_dob` — the same tokens "
        "in a different order within a date-of-birth block — which is stronger "
        "evidence than a single shared token, not weaker.",
        "",
        "### Does the policy find what the humans found?",
        "",
        "Held against the adjudications, with every human verdict withheld from "
        "the matcher:",
        "",
        "| | n |",
        "| --- | ---: |",
        f"| Pairs the reviewer judged **incorrect** | {pv['known_incorrect']} |",
        f"| … withheld by the policy alone | **{pv['known_incorrect_withheld_by_policy']}** |",
        f"| Pairs the reviewer judged **correct** | {pv['known_correct']} |",
        f"| … merged by the policy alone | **{pv['known_correct_merged_by_policy']}** |",
        "",
        f"The {pv['known_correct'] - pv['known_correct_merged_by_policy']} correct "
        "pairs the policy withholds are restored by the verdicts already on file: "
        "a `correct` adjudication promotes a proposal into a match. That is the "
        "only route by which a withheld tier enters the map, and it is not "
        "automatic.",
        "",
        "## Effect on the headline match rate",
        "",
        "Both rows below are recomputed by this script from the same data, not "
        "quoted. Human verdicts are excluded from both so the comparison isolates "
        "the rule change.",
        "",
        "| Policy | Merged | Match rate |",
        "| --- | ---: | ---: |",
        f"| Pre-Phase-4: all tiers merge, any shared token counts | "
        f"{prev['matched']:,} | {100 * prev['match_rate']:.1f}% |",
        f"| Phase 4: exact / name-order / shared-surname only | "
        f"{cur['matched']:,} | **{100 * cur['match_rate']:.1f}%** |",
        f"| Difference | {cur['matched'] - prev['matched']:+,} | "
        f"{100 * (cur['match_rate'] - prev['match_rate']):+.1f}pp |",
        "",
        "Then the human verdicts, and the errors expected to remain in the merged "
        "rows nobody reviewed. Withheld tiers carry no residual because they "
        "contribute nothing to the rate.",
        "",
        "| Quantity | Value | Status |",
        "| --- | ---: | --- |",
        f"| Match rate as the policy merged it | {100 * res['match_rate_as_merged']:.1f}% | observed |",
        f"| After the reviewer's rejections and promotions | "
        f"{100 * res['match_rate_after_adjudication']:.1f}% | observed |",
        f"| Less the errors expected to remain unreviewed "
        f"({res['expected_incorrect_remaining']}) | "
        f"**{100 * res['corrected_match_rate']:.1f}%** | estimated |",
        f"| 95% interval on the estimate | "
        f"{100 * res['corrected_match_rate_ci95'][0]:.1f}%–"
        f"{100 * res['corrected_match_rate_ci95'][1]:.1f}% | estimated |",
        "",
        "Rejected matches are not merely reported. They are demoted to "
        "`no_match` with reason `manual_review_rejected` when the identity map is "
        "rebuilt, so the error the review found is corrected in the artifact every "
        "downstream phase reads.",
        "",
    ]
    if res["incorrect_examples"]:
        L += ["### Matches judged incorrect", "",
              "| ASA | Transfermarkt | Tier | Merged? | Similarity | Reviewer note |",
              "| --- | --- | --- | :---: | ---: | --- |"]
        for e in res["incorrect_examples"]:
            L.append(f"| {e['asa_name']} | {e['tm_name']} | `{e['matching_method']}` | "
                     f"{'yes' if e['merged_by_policy'] else 'withheld'} | "
                     f"{e['name_similarity']} | {e['reviewer_note']} |")
        L.append("")
    if res["unclear_examples"]:
        L += ["### Matches judged unclear", "",
              "| ASA | Transfermarkt | Tier | Merged? | Similarity | Reviewer note |",
              "| --- | --- | --- | :---: | ---: | --- |"]
        for e in res["unclear_examples"]:
            L.append(f"| {e['asa_name']} | {e['tm_name']} | `{e['matching_method']}` | "
                     f"{'yes' if e['merged_by_policy'] else 'withheld'} | "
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

    # Built once and threaded through: `pre` is the map as the accept policy
    # produces it, before any human verdict, and both the packet and the
    # before/after accounting are read off the same object.
    pre = build_identity_map(cfg)
    packet = build_packet(cfg, pre)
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

    res = score(cfg, pre, packet, adjudications)
    reports = cfg.path("reports")
    (reports / "identity_review.md").write_text(render(cfg, res), encoding="utf-8")
    (reports / "identity_review.json").write_text(
        jsonio.dumps(res), encoding="utf-8")

    for method, m in sorted(res["by_method"].items(),
                            key=lambda kv: -(kv[1]["error_rate"] or 0)):
        rate = "n/a" if m["error_rate"] is None else f"{100 * m['error_rate']:5.1f}%"
        log.info("    %-22s %-9s error %s  (%d/%d decided, %d candidates)",
                 method, "merged" if m["merged_by_policy"] else "withheld",
                 rate, m["incorrect"], m["decided"], m["candidates"])
    log.info("match rate: %.1f%% under the previous policy -> %.1f%% under the "
             "current one (both pre-adjudication)",
             100 * res["previous_policy"]["match_rate"],
             100 * res["current_policy"]["match_rate"])
    log.info("%.1f%% as merged -> %.1f%% after adjudication -> %.1f%% corrected "
             "[%.1f%%, %.1f%%]",
             100 * res["match_rate_as_merged"],
             100 * res["match_rate_after_adjudication"],
             100 * res["corrected_match_rate"],
             100 * res["corrected_match_rate_ci95"][0],
             100 * res["corrected_match_rate_ci95"][1])


if __name__ == "__main__":
    main()
