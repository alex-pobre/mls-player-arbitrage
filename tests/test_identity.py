"""Tests for entity-resolution tier assignment.

The rules that matter: exact name+DOB is the only tier accepted without review,
ambiguity never auto-merges, and a non-match records *why* -- absence from the
source and a name disagreement are different findings and the survivorship
analysis depends on telling them apart.
"""

from __future__ import annotations

import collections

import pandas as pd
import pytest

from src.data.identity import (
    REASON_AMBIGUOUS,
    REASON_DOB_NO_NAME,
    REASON_NO_ASA_DOB,
    REASON_NO_DOB_RECORD,
    _match_one,
)
from src.utils.naming import normalize_name, significant_tokens

MIN_TOKEN_LEN = 4
FUZZY = 0.72


def tm_record(name: str, player_id: str) -> dict:
    norm = normalize_name(name)
    return {"player_id": player_id, "name": name, "norm_name": norm,
            "tokens": significant_tokens(norm, MIN_TOKEN_LEN)}


def index(records: list[tuple[str, str, str]]):
    """Build the (by_dob, by_name) lookups from (name, dob, id) triples."""
    by_dob = collections.defaultdict(list)
    by_name = collections.defaultdict(list)
    for name, dob, pid in records:
        rec = tm_record(name, pid)
        by_dob[dob].append(rec)
        by_name[rec["norm_name"]].append(rec)
    return by_dob, by_name


def match(name: str, dob: str | None, records):
    by_dob, by_name = index(records)
    return _match_one(
        name,
        pd.Timestamp(dob) if dob else pd.NaT,
        by_dob, by_name, MIN_TOKEN_LEN, FUZZY,
    )


class TestTier1Exact:
    def test_exact_name_and_dob(self) -> None:
        cand, method, conf, reason = match(
            "Carlos Vela", "1989-03-01", [("Carlos Vela", "1989-03-01", "TM1")])
        assert cand["player_id"] == "TM1"
        assert method == "exact_name_dob"
        assert conf == 1.00
        assert reason == ""

    def test_accents_do_not_block_exact_match(self) -> None:
        _, method, conf, _ = match(
            "Marco Ureña", "1990-03-05", [("Marco Urena", "1990-03-05", "TM1")])
        assert method == "exact_name_dob"
        assert conf == 1.00

    def test_same_name_different_dob_is_not_a_match(self) -> None:
        cand, method, _, reason = match(
            "Carlos Vela", "1989-03-01", [("Carlos Vela", "1995-01-01", "TM1")])
        # A unique same-name record exists, so it is offered at low confidence
        # for review -- never as a confident match.
        assert method == "name_only_unique"
        assert cand["player_id"] == "TM1"


class TestTier2Token:
    def test_shared_surname_token_within_dob_block(self) -> None:
        cand, method, conf, _ = match(
            "Maxi Urruti", "1991-02-22",
            [("Maximiliano Urruti", "1991-02-22", "TM1")])
        assert cand["player_id"] == "TM1"
        assert method == "token_name_dob"
        assert conf == 0.90

    def test_ambiguous_token_never_auto_merges(self) -> None:
        cand, method, _, reason = match(
            "Jose Martinez", "1994-01-01",
            [("Jose Martinez Silva", "1994-01-01", "TM1"),
             ("Carlos Martinez", "1994-01-01", "TM2")])
        assert cand is None
        assert reason == REASON_AMBIGUOUS

    def test_short_particle_is_not_evidence(self) -> None:
        """Two different people sharing only 'de' must not match."""
        cand, _, _, reason = match(
            "Juan de Cruz", "1990-01-01", [("Pedro de Fuente", "1990-01-01", "TM1")])
        assert cand is None
        assert reason in (REASON_DOB_NO_NAME, REASON_AMBIGUOUS)


class TestTier3Fuzzy:
    def test_transliteration_variant(self) -> None:
        cand, method, conf, _ = match(
            "Ezequiel Barco", "1999-03-29", [("Esequiel Barco", "1999-03-29", "TM1")])
        assert cand["player_id"] == "TM1"
        # "barco" is a shared significant token, so this resolves at T2.
        assert method in ("token_name_dob", "fuzzy_name_dob")
        assert conf >= 0.75

    def test_near_tie_goes_to_review_not_a_guess(self) -> None:
        cand, _, _, reason = match(
            "Jon Smith", "1990-01-01",
            [("Jonn Smyth", "1990-01-01", "TM1"), ("Jonn Smyth", "1990-01-01", "TM2")])
        assert cand is None
        assert reason == REASON_AMBIGUOUS


class TestNoMatchReasons:
    def test_dob_absent_from_source_is_distinct(self) -> None:
        """The key signal for survivorship: the player simply is not there."""
        cand, _, _, reason = match(
            "Matt Besler", "1987-02-11", [("Someone Else", "1999-09-09", "TM1")])
        assert cand is None
        assert reason == REASON_NO_DOB_RECORD

    def test_dob_present_but_name_disagrees(self) -> None:
        cand, _, _, reason = match(
            "Matt Besler", "1987-02-11", [("Unrelated Person", "1987-02-11", "TM1")])
        assert cand is None
        assert reason == REASON_DOB_NO_NAME

    def test_missing_asa_dob_recorded(self) -> None:
        cand, _, _, reason = match(
            "Some Player", None,
            [("Other One", "1990-01-01", "TM1"), ("Other Two", "1991-01-01", "TM2")])
        assert cand is None
        assert reason == REASON_NO_ASA_DOB

    def test_missing_dob_still_allows_unique_name_for_review(self) -> None:
        cand, method, conf, _ = match(
            "Some Player", None, [("Some Player", "1990-01-01", "TM1")])
        assert cand["player_id"] == "TM1"
        assert method == "name_only_unique"
        assert conf == 0.40


class TestReviewPolicy:
    @pytest.mark.parametrize(("name", "dob", "records", "expect_review"), [
        ("Carlos Vela", "1989-03-01", [("Carlos Vela", "1989-03-01", "TM1")], False),
        ("Maxi Urruti", "1991-02-22", [("Maximiliano Urruti", "1991-02-22", "TM1")], True),
        ("Some Player", None, [("Some Player", "1990-01-01", "TM1")], True),
    ])
    def test_only_exact_matches_skip_review(self, name, dob, records, expect_review) -> None:
        _, method, _, _ = match(name, dob, records)
        assert (method != "exact_name_dob") == expect_review

    def test_confidence_ordering_reflects_evidence(self) -> None:
        exact = match("A Player", "1990-01-01", [("A Player", "1990-01-01", "T")])[2]
        token = match("Maxi Urruti", "1991-02-22",
                      [("Maximiliano Urruti", "1991-02-22", "T")])[2]
        name_only = match("A Player", None, [("A Player", "1990-01-01", "T")])[2]
        assert exact > token > name_only
