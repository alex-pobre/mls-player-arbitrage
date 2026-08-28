"""Build ``player_identity_map`` -- the crosswalk between source player IDs.

Design commitments
------------------
1. **American Soccer Analysis owns identity.** ASA carries a stable
   ``player_id`` shared by its performance *and* salary endpoints, so the spine
   needs no matching at all. The canonical ID is the ASA ID.

2. **Nothing is dropped.** Unmatched and low-confidence records are written out
   with an explicit reason code, never filtered away (Phase 1 gate condition D).
   The unmatched set is evidence for the survivorship analysis, not noise.

3. **Uncertain identities are never silently merged.** Anything below an exact
   name+DOB agreement carries ``manual_review_flag = True``.

4. **A tier is only merged if its measured error rate supports it.** The Phase 3
   sampled review put the fuzzy tier at 75% wrong and the name-only tier at
   100% wrong. Those tiers now *propose* a candidate and stop; only a human
   verdict promotes a proposal to a match. See `reports/identity_review.md`.

5. **The population frame comes from ASA, never from match success.** Defining
   the population as "players we could match" would condition it on a future
   property -- being retained in a 2026 Transfermarkt snapshot.

Matching tiers (ASA -> Transfermarkt), all but T4 blocked on exact date of birth:

===== ================================================ ========== ======== ======
Tier   Rule                                             Confidence Merged   Review
===== ================================================ ========== ======== ======
T1     exact normalised name + exact DOB                1.00       yes      no
T1b    same significant tokens, different order + DOB   0.95       yes      yes
T2     exact DOB + a shared SURNAME token               0.90       yes      yes
T2b    exact DOB + shared given name only               0.50       proposal yes
T3     exact DOB + name similarity >= threshold         0.75       proposal yes
T4     unique exact name, DOB absent/disagreeing        0.40       proposal yes
none   no acceptable candidate -- reason recorded       0.00       no       yes
===== ================================================ ========== ======== ======

A *proposal* is a candidate recorded in the ``proposed_*`` columns with
``source_player_id`` left null. Nothing downstream joins on it, and the review
queue carries it with its evidence so a reviewer can promote or reject it.

Which tiers are merged is configuration (``entity_resolution.auto_accept_methods``),
not a constant, so the policy is stated in one readable place and a reviewer can
see it change.

Usage:
    python -m src.data.identity
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
from pathlib import Path

import pandas as pd

from src.utils.config import Config, load_config
from src.utils.logging import get_logger
from src.utils.naming import (
    is_name_order_variant,
    name_similarity,
    normalize_name,
    significant_tokens,
    surname_tokens,
)

log = get_logger(__name__)

# Human adjudications from the Phase 3 sampled review, if present. A verdict of
# `incorrect` is not a hint -- it is a reviewer stating that two records are
# different people, with the evidence recorded alongside. Those matches are
# demoted rather than left in place; see reports/identity_review.md.
ADJUDICATION_PATH = "identity_review_adjudications.csv"

# Reason codes for a non-match. Kept explicit so the survivorship analysis can
# distinguish "absent from the redistribution" from "we failed to match".
REASON_NO_DOB_RECORD = "no_tm_record_for_dob"
REASON_DOB_NO_NAME = "dob_present_no_name_agreement"
REASON_AMBIGUOUS = "ambiguous_candidates"
REASON_NO_ASA_DOB = "asa_dob_missing"
REASON_REVIEW_REJECTED = "manual_review_rejected"
# A candidate was found, in a tier whose measured error rate does not justify
# merging it. Distinct from every reason above: there IS a candidate, and it is
# carried in the `proposed_*` columns for a reviewer. Not a coverage finding.
REASON_NOT_AUTO_ACCEPTED = "tier_not_auto_accepted"

# How a merged row came to be merged. Kept separate from `matching_method`, which
# always names the tier that produced the candidate, so that promoting a proposal
# after review does not erase the evidence that produced it.
ACCEPTED_AUTO = "auto_tier"
ACCEPTED_MANUAL = "manual_review"


def build_population_frame(cfg: Config, interim: Path) -> pd.DataFrame:
    """Player-seasons meeting the minutes threshold, from ASA only.

    Returns one row per player with the seasons they qualified in. Used to mark
    which identity rows belong to the modelling population.
    """
    min_minutes = int(cfg.require("entity_resolution", "population_min_minutes"))
    first = int(cfg.require("seasons", "panel_first"))
    last = int(cfg.require("seasons", "panel_last"))

    xg = pd.read_parquet(interim / "asa_player_xgoals.parquet")
    qual = xg[
        (xg["minutes_played"] >= min_minutes)
        & (xg["season"].between(first, last))
    ]
    frame = (
        qual.groupby("player_id")
        .agg(
            qualifying_seasons=("season", "nunique"),
            first_qualifying_season=("season", "min"),
            last_qualifying_season=("season", "max"),
            total_minutes=("minutes_played", "sum"),
        )
        .reset_index()
    )
    log.info(
        "population frame: %d players with >=%d min in >=1 season %d-%d",
        len(frame), min_minutes, first, last,
    )
    return frame


def _match_one(
    asa_name: str,
    asa_dob: pd.Timestamp,
    by_dob: dict[str, list[dict]],
    by_name: dict[str, list[dict]],
    min_token_len: int,
    fuzzy_threshold: float,
    require_shared_surname: bool = True,
) -> tuple[dict | None, str, float, str]:
    """Resolve a single ASA player against Transfermarkt.

    Returns ``(candidate_or_None, matching_method, confidence, reason)``.

    ``require_shared_surname=False`` restores the pre-Phase-4 T2 rule, where any
    shared significant token merged. It exists so the effect of the change is a
    number this repository can recompute rather than one quoted from a review.
    """
    norm = normalize_name(asa_name)

    if pd.isna(asa_dob):
        # Fall back to a unique exact name, but never auto-accept it.
        cands = by_name.get(norm, [])
        if len(cands) == 1:
            return cands[0], "name_only_unique", 0.40, ""
        return None, "", 0.0, REASON_NO_ASA_DOB

    dob_key = asa_dob.strftime("%Y-%m-%d")
    cands = by_dob.get(dob_key, [])

    if not cands:
        # No Transfermarkt player shares this date of birth at all. This is
        # absence from the redistribution, not a matching failure -- an
        # important distinction for the survivorship analysis.
        solo = by_name.get(norm, [])
        if len(solo) == 1:
            return solo[0], "name_only_unique", 0.40, ""
        return None, "", 0.0, REASON_NO_DOB_RECORD

    # T1 -- exact normalised name within the DOB block.
    exact = [c for c in cands if c["norm_name"] == norm]
    if len(exact) == 1:
        return exact[0], "exact_name_dob", 1.00, ""
    if len(exact) > 1:
        return None, "", 0.0, REASON_AMBIGUOUS

    # T1b -- the same name under a different ordering convention. ASA writes
    # East Asian names surname-first, the redistribution surname-last; the
    # surname rule below is positional and would reject them, so the ordering
    # case is settled before it is reached.
    reordered = [c for c in cands if is_name_order_variant(norm, c["norm_name"], min_token_len)]
    if len(reordered) == 1:
        return reordered[0], "name_order_dob", 0.95, ""
    if len(reordered) > 1:
        return None, "", 0.0, REASON_AMBIGUOUS

    # T2 -- a shared SURNAME token within the DOB block.
    #
    # Tightened after the Phase 3 review: every one of the three false token
    # matches shared only a given name, and every one of the 32 correct ones
    # shared a surname. A shared date of birth plus a shared given name is a
    # coincidence two Davids can produce; a shared date of birth plus a shared
    # surname is not.
    surnames = surname_tokens(norm, min_token_len)
    if require_shared_surname and surnames:
        shared = [c for c in cands if surnames & c["surnames"]]
        if len(shared) == 1:
            return shared[0], "token_name_dob", 0.90, ""
        if len(shared) > 1:
            return None, "", 0.0, REASON_AMBIGUOUS

    # T2b -- shares a significant token, but not a surname on both sides. This
    # is the evidence shape the review found to be unreliable. Recorded as its
    # own tier so the policy is visible in the review queue rather than
    # disguised as a fuzzy near-miss.
    tokens = significant_tokens(norm, min_token_len)
    if tokens:
        shared = [c for c in cands if tokens & c["tokens"]]
        if len(shared) == 1:
            method = "given_name_only_dob" if require_shared_surname else "token_name_dob"
            conf = 0.50 if require_shared_surname else 0.90
            return shared[0], method, conf, ""
        if len(shared) > 1:
            return None, "", 0.0, REASON_AMBIGUOUS

    # T3 -- fuzzy name agreement within the DOB block. Catches short forms
    # such as "Maxi Urruti" against "Maximiliano Urruti".
    scored = sorted(
        ((name_similarity(norm, c["norm_name"]), c) for c in cands),
        key=lambda t: t[0],
        reverse=True,
    )
    if scored and scored[0][0] >= fuzzy_threshold:
        # Require a clear winner; near-ties go to manual review instead.
        if len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.05:
            return scored[0][1], "fuzzy_name_dob", 0.75, ""
        return None, "", 0.0, REASON_AMBIGUOUS

    return None, "", 0.0, REASON_DOB_NO_NAME


def build_identity_map(cfg: Config) -> pd.DataFrame:
    interim = cfg.path("interim")
    er = cfg.require("entity_resolution")
    min_token_len = int(er["min_significant_token_len"])
    fuzzy_threshold = float(er["fuzzy_similarity_threshold"])
    auto_accept = set(er["auto_accept_methods"])
    require_surname = bool(er["require_shared_surname_for_token_tier"])

    asa = pd.read_parquet(interim / "asa_players.parquet")
    population = build_population_frame(cfg, interim)
    pop_ids = set(population["player_id"])

    rows: list[dict] = []

    # -- ASA rows: identity is native, no matching required ----------------
    for r in asa.itertuples(index=False):
        rows.append({
            "canonical_player_id": r.player_id,
            "source": "asa",
            "source_player_id": r.player_id,
            "source_name": r.player_name,
            "matching_method": "id_native",
            "confidence": 1.00,
            "accepted_via": ACCEPTED_AUTO,
            "proposed_source_player_id": None,
            "proposed_source_name": None,
            "proposed_method": "",
            "proposed_confidence": 0.0,
            "manual_review_flag": False,
            "no_match_reason": "",
            "in_population": r.player_id in pop_ids,
        })

    if not cfg.overlay_enabled:
        log.warning("overlay disabled -- identity map contains ASA rows only")
        return pd.DataFrame(rows)

    # -- Transfermarkt rows ------------------------------------------------
    tm = pd.read_parquet(interim / "tm_players.parquet")
    by_dob: dict[str, list[dict]] = collections.defaultdict(list)
    by_name: dict[str, list[dict]] = collections.defaultdict(list)
    for r in tm.itertuples(index=False):
        norm = normalize_name(r.name)
        rec = {
            "player_id": str(r.player_id),
            "name": r.name,
            "norm_name": norm,
            "tokens": significant_tokens(norm, min_token_len),
            "surnames": surname_tokens(norm, min_token_len),
        }
        if pd.notna(r.date_of_birth):
            by_dob[r.date_of_birth.strftime("%Y-%m-%d")].append(rec)
        by_name[norm].append(rec)

    counts: collections.Counter = collections.Counter()
    for r in asa.itertuples(index=False):
        cand, method, conf, reason = _match_one(
            r.player_name, r.birth_date, by_dob, by_name,
            min_token_len, fuzzy_threshold, require_surname,
        )
        in_pop = r.player_id in pop_ids
        # A candidate in a tier outside the accept policy is a proposal: it is
        # recorded with its evidence but never merged, so no downstream join
        # can pick it up before a human has ruled on it.
        merged = cand is not None and method in auto_accept
        proposed = cand is not None and not merged
        rows.append({
            "canonical_player_id": r.player_id,
            "source": "transfermarkt",
            "source_player_id": cand["player_id"] if merged else None,
            "source_name": cand["name"] if merged else None,
            "matching_method": method if merged else "no_match",
            "confidence": conf if merged else 0.0,
            "accepted_via": ACCEPTED_AUTO if merged else "",
            "proposed_source_player_id": cand["player_id"] if proposed else None,
            "proposed_source_name": cand["name"] if proposed else None,
            "proposed_method": method if proposed else "",
            "proposed_confidence": conf if proposed else 0.0,
            # Only an exact name+DOB agreement is accepted without review.
            "manual_review_flag": method != "exact_name_dob",
            "no_match_reason": (
                "" if merged
                else REASON_NOT_AUTO_ACCEPTED if proposed
                else reason
            ),
            "in_population": in_pop,
        })
        if in_pop:
            if merged:
                counts[f"merged:{method}"] += 1
            elif proposed:
                counts[f"proposed:{method}"] += 1
            else:
                counts[f"no_match:{reason}"] += 1

    total = sum(counts.values())
    log.info("population match outcomes (n=%d):", total)
    for k, v in counts.most_common():
        log.info("    %-40s %5d  %5.1f%%", k, v, 100 * v / total)
    merged_n = sum(v for k, v in counts.items() if k.startswith("merged:"))
    log.info("    %-40s %5d  %5.1f%%", "TOTAL MERGED", merged_n, 100 * merged_n / total)

    return pd.DataFrame(rows)


def apply_adjudications(cfg: Config, idmap: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Let a human reviewer's verdict override the automated tiers, both ways.

    The tiers accept or withhold a match on generic evidence. A reviewer who has
    compared name, date of birth, nationality, position and height has strictly
    better evidence than any of them, so the verdict wins in both directions:

    * ``incorrect`` -- the records describe two different people. The row becomes
      ``no_match`` with reason ``manual_review_rejected``, and any proposal on it
      is cleared, so the error the review found is corrected rather than merely
      reported.
    * ``correct`` -- the review the row was waiting for has happened. An accepted
      match rises to certainty; a *proposal* is promoted into a real match,
      stamped ``accepted_via = manual_review``. This is the only route by which a
      tier outside the accept policy ever enters the map, and it is not automatic
      by construction.

    ``matching_method`` keeps naming the tier that produced the candidate even
    after promotion; ``accepted_via`` records who accepted it.

    The file is optional. Without it the map is exactly what the matcher
    produced, which keeps a fresh clone reproducible before any review exists.
    """
    path = cfg.path("external") / ADJUDICATION_PATH
    if not path.exists():
        log.info("no adjudications at %s -- identity map left as matched", path)
        return idmap, {"applied": False, "path": str(path)}

    adj = pd.read_csv(path)
    rejected = set(adj.loc[adj["verdict"] == "incorrect", "canonical_player_id"])
    confirmed = set(adj.loc[adj["verdict"] == "correct", "canonical_player_id"])
    contradictory = rejected & confirmed
    if contradictory:
        raise SystemExit(
            f"{path} records both verdicts for {sorted(contradictory)} -- a "
            f"player cannot be the same person and a different one")

    is_tm = idmap["source"] == "transfermarkt"
    has_match = idmap["source_player_id"].notna()
    has_proposal = idmap["proposed_source_player_id"].notna()

    demote = is_tm & idmap["canonical_player_id"].isin(rejected) & (has_match | has_proposal)
    idmap.loc[demote, ["source_player_id", "source_name",
                       "proposed_source_player_id", "proposed_source_name"]] = None
    idmap.loc[demote, ["matching_method", "proposed_method"]] = ["no_match", ""]
    idmap.loc[demote, ["confidence", "proposed_confidence"]] = 0.0
    idmap.loc[demote, "accepted_via"] = ""
    idmap.loc[demote, "manual_review_flag"] = False
    idmap.loc[demote, "no_match_reason"] = REASON_REVIEW_REJECTED

    is_confirmed = is_tm & idmap["canonical_player_id"].isin(confirmed)
    promote = is_confirmed & ~has_match & has_proposal
    idmap.loc[promote, "source_player_id"] = idmap.loc[promote, "proposed_source_player_id"]
    idmap.loc[promote, "source_name"] = idmap.loc[promote, "proposed_source_name"]
    idmap.loc[promote, "matching_method"] = idmap.loc[promote, "proposed_method"]
    idmap.loc[promote, "no_match_reason"] = ""
    # The proposal has been decided, so it stops being one: `matching_method`
    # now carries the tier and `accepted_via` records who accepted it. Leaving
    # the columns populated would make a settled row look like a pending one.
    idmap.loc[promote, ["proposed_source_player_id", "proposed_source_name"]] = None
    idmap.loc[promote, "proposed_method"] = ""
    idmap.loc[promote, "proposed_confidence"] = 0.0

    confirm = is_confirmed & (has_match | promote)
    idmap.loc[confirm, "confidence"] = 1.00
    idmap.loc[confirm, "manual_review_flag"] = False
    idmap.loc[promote, "accepted_via"] = ACCEPTED_MANUAL

    summary = {
        "applied": True,
        "path": str(path),
        "adjudications": int(len(adj)),
        "demoted_to_no_match": int(demote.sum()),
        "promoted_from_proposal": int(promote.sum()),
        "confirmed": int(confirm.sum()),
    }
    log.info("adjudications applied: %d demoted to no_match, %d promoted from "
             "proposal, %d confirmed",
             summary["demoted_to_no_match"], summary["promoted_from_proposal"],
             summary["confirmed"])
    return idmap, summary


def check_known_absent(cfg: Config, idmap: pd.DataFrame) -> list[dict]:
    """Regression fixture -- Phase 1 gate condition D.

    These players have substantial MLS careers and live transfermarkt.com pages
    but are absent from the CC0 redistribution. They must resolve to NO MATCH.
    If one ever matches, the redistribution's coverage changed and the
    survivorship analysis needs revisiting -- which is exactly what we want to
    be told.
    """
    names = cfg.get("entity_resolution", "known_absent_from_transfermarkt", default=[]) or []
    asa_rows = idmap[idmap["source"] == "asa"]
    tm_rows = idmap[idmap["source"] == "transfermarkt"].set_index("canonical_player_id")

    results = []
    for name in names:
        target = normalize_name(name)
        # Locate the player on the ASA side by name, then inspect how their
        # Transfermarkt row resolved.
        ids = asa_rows.loc[
            asa_rows["source_name"].map(lambda s: normalize_name(str(s)) == target),
            "canonical_player_id",
        ].tolist()
        if not ids:
            results.append({
                "name": name, "expected": "no_match", "observed": "absent_from_asa",
                "passed": False,
                "note": "not found in ASA either -- check the spelling in config",
            })
            continue
        observed = "no_match"
        for pid in ids:
            if pid in tm_rows.index:
                row = tm_rows.loc[pid]
                if pd.notna(row["source_player_id"]):
                    observed = f"matched:{row['matching_method']}"
        results.append({
            "name": name,
            "expected": "no_match",
            "observed": observed,
            "passed": observed == "no_match",
        })
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)

    idmap = build_identity_map(cfg)
    idmap, adjudication_summary = apply_adjudications(cfg, idmap)
    out = cfg.path("processed") / "player_identity_map.parquet"
    idmap.to_parquet(out, index=False)
    log.info("wrote %s (%d rows)", out, len(idmap))

    # Manual review queue: everything that is not an exact, confident match.
    review = idmap[
        (idmap["source"] == "transfermarkt")
        & idmap["manual_review_flag"]
        & idmap["in_population"]
    ].copy()
    review = review.sort_values(["confidence", "canonical_player_id"], ascending=[False, True])
    review_path = cfg.path("processed") / "identity_review_queue.csv"
    review.to_csv(review_path, index=False, encoding="utf-8")
    log.info("wrote %s (%d rows needing review)", review_path, len(review))

    fixture = check_known_absent(cfg, idmap)
    pop = int(idmap[(idmap["source"] == "asa") & idmap["in_population"]].shape[0])
    tm_pop = idmap[(idmap["source"] == "transfermarkt") & idmap["in_population"]]
    matched = int(tm_pop["source_player_id"].notna().sum())
    summary = {
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "overlay_enabled": cfg.overlay_enabled,
        "rows": int(len(idmap)),
        "population_size": pop,
        "population_matched": matched,
        "population_match_rate": round(matched / pop, 4) if pop else 0.0,
        "matched_by_method": {
            str(k): int(v) for k, v in
            tm_pop.loc[tm_pop["source_player_id"].notna(), "matching_method"]
            .value_counts().items()
        },
        "proposals_awaiting_review": {
            str(k): int(v) for k, v in
            tm_pop.loc[tm_pop["proposed_source_player_id"].notna(), "proposed_method"]
            .value_counts().items()
        },
        "auto_accept_methods": list(cfg.require("entity_resolution", "auto_accept_methods")),
        "known_absent_fixture": fixture,
        "adjudications": adjudication_summary,
    }
    log.info("population match rate %.1f%% (%d/%d)", 100 * matched / pop, matched, pop)
    (cfg.path("processed") / "_identity_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    for f in fixture:
        log.info("fixture %-22s expected=%s observed=%s %s",
                 f["name"], f["expected"], f["observed"], "PASS" if f["passed"] else "FAIL")


if __name__ == "__main__":
    main()
