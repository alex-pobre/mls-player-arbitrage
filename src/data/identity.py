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

4. **The population frame comes from ASA, never from match success.** Defining
   the population as "players we could match" would condition it on a future
   property -- being retained in a 2026 Transfermarkt snapshot.

Matching tiers (ASA -> Transfermarkt), all blocked on exact date of birth:

===== ================================================ ========== ======
Tier   Rule                                             Confidence Review
===== ================================================ ========== ======
T1     exact normalised name + exact DOB                1.00       no
T2     exact DOB + one shared significant name token    0.90       yes
T3     exact DOB + name similarity >= threshold         0.75       yes
T4     unique exact name, DOB absent/disagreeing        0.40       yes
none   no acceptable candidate -- reason recorded       0.00       yes
===== ================================================ ========== ======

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
from src.utils.naming import name_similarity, normalize_name, significant_tokens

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
) -> tuple[dict | None, str, float, str]:
    """Resolve a single ASA player against Transfermarkt.

    Returns ``(candidate_or_None, matching_method, confidence, reason)``.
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

    # T2 -- a shared significant token within the DOB block.
    tokens = significant_tokens(norm, min_token_len)
    if tokens:
        shared = [c for c in cands if tokens & c["tokens"]]
        if len(shared) == 1:
            return shared[0], "token_name_dob", 0.90, ""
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
        }
        if pd.notna(r.date_of_birth):
            by_dob[r.date_of_birth.strftime("%Y-%m-%d")].append(rec)
        by_name[norm].append(rec)

    counts: collections.Counter = collections.Counter()
    for r in asa.itertuples(index=False):
        cand, method, conf, reason = _match_one(
            r.player_name, r.birth_date, by_dob, by_name,
            min_token_len, fuzzy_threshold,
        )
        in_pop = r.player_id in pop_ids
        rows.append({
            "canonical_player_id": r.player_id,
            "source": "transfermarkt",
            "source_player_id": cand["player_id"] if cand else None,
            "source_name": cand["name"] if cand else None,
            "matching_method": method or "no_match",
            "confidence": conf,
            # Only an exact name+DOB agreement is accepted without review.
            "manual_review_flag": method != "exact_name_dob",
            "no_match_reason": reason,
            "in_population": in_pop,
        })
        if in_pop:
            counts[method or f"no_match:{reason}"] += 1

    log.info("population match outcomes (n=%d):", sum(counts.values()))
    for k, v in counts.most_common():
        log.info("    %-34s %5d  %5.1f%%", k, v, 100 * v / sum(counts.values()))

    return pd.DataFrame(rows)


def apply_adjudications(cfg: Config, idmap: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Demote matches a human reviewer judged to be different people.

    The automated tiers accept a match on evidence; a reviewer who has compared
    name, date of birth, nationality, position and height and concluded the
    records describe two different people has strictly better evidence. Those
    rows become ``no_match`` with reason ``manual_review_rejected``, so the
    error the review found is corrected rather than merely reported.

    Verdicts of ``correct`` are recorded as confirmations: they raise the row's
    confidence to certainty and clear its review flag, because the review it
    was waiting for has happened.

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

    is_tm = idmap["source"] == "transfermarkt"
    demote = is_tm & idmap["canonical_player_id"].isin(rejected)
    idmap.loc[demote, ["source_player_id", "source_name"]] = None
    idmap.loc[demote, "matching_method"] = "no_match"
    idmap.loc[demote, "confidence"] = 0.0
    idmap.loc[demote, "manual_review_flag"] = False
    idmap.loc[demote, "no_match_reason"] = REASON_REVIEW_REJECTED

    confirm = is_tm & idmap["canonical_player_id"].isin(confirmed)
    idmap.loc[confirm, "confidence"] = 1.00
    idmap.loc[confirm, "manual_review_flag"] = False

    summary = {
        "applied": True,
        "path": str(path),
        "adjudications": int(len(adj)),
        "demoted_to_no_match": int(demote.sum()),
        "confirmed": int(confirm.sum()),
    }
    log.info("adjudications applied: %d demoted to no_match, %d confirmed",
             summary["demoted_to_no_match"], summary["confirmed"])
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
    summary = {
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "overlay_enabled": cfg.overlay_enabled,
        "rows": int(len(idmap)),
        "population_size": int(idmap[(idmap["source"] == "asa") & idmap["in_population"]].shape[0]),
        "known_absent_fixture": fixture,
        "adjudications": adjudication_summary,
    }
    (cfg.path("processed") / "_identity_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    for f in fixture:
        log.info("fixture %-22s expected=%s observed=%s %s",
                 f["name"], f["expected"], f["observed"], "PASS" if f["passed"] else "FAIL")


if __name__ == "__main__":
    main()
