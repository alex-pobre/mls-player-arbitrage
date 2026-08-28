"""Tests for entity-resolution tier assignment.

The rules that matter: exact name+DOB is the only tier accepted without review,
ambiguity never auto-merges, and a non-match records *why* -- absence from the
source and a name disagreement are different findings and the survivorship
analysis depends on telling them apart.

Since the Phase 3 gate, two further rules are load-bearing and are pinned here
against the evidence that produced them (`reports/identity_review.md`):

* A shared GIVEN name is not a match. All three false token matches the sampled
  review found shared only a given name; all 32 correct ones shared a surname.
* The fuzzy and name-only tiers propose, they do not merge. Measured at 75% and
  100% wrong respectively.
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
from src.utils.naming import normalize_name, significant_tokens, surname_tokens

# Tiers merged into the map without a human verdict. Mirrors
# `entity_resolution.auto_accept_methods` in config.yaml; the test that they
# agree is `test_config_accept_policy_matches_this_module`.
AUTO_ACCEPT = {"exact_name_dob", "name_order_dob", "token_name_dob"}

MIN_TOKEN_LEN = 4
FUZZY = 0.72


def tm_record(name: str, player_id: str) -> dict:
    norm = normalize_name(name)
    return {"player_id": player_id, "name": name, "norm_name": norm,
            "tokens": significant_tokens(norm, MIN_TOKEN_LEN),
            "surnames": surname_tokens(norm, MIN_TOKEN_LEN)}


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


class TestSurnameRequirement:
    """The Phase 3 gate change: a shared given name is not evidence of identity.

    These three pairs are the actual false matches the sampled human review
    found. Each shares a date of birth and a given name and nothing else, and
    each is a different person.
    """

    @pytest.mark.parametrize(("asa", "tm"), [
        ("David Mateos", "David Luiz"),
        ("Jordy Delem", "Jordy Kamba Kalonga"),
        ("Jeffrey Gal", "Jeffrey Ket"),
    ])
    def test_known_false_matches_are_not_merged(self, asa, tm) -> None:
        _, method, _, _ = match(asa, "1990-01-01", [(tm, "1990-01-01", "TM1")])
        assert method not in AUTO_ACCEPT, (
            f"{asa} / {tm} share only a given name and are different people"
        )

    def test_given_name_only_is_its_own_tier_not_a_silent_drop(self) -> None:
        """The candidate is still surfaced -- withheld, not discarded."""
        cand, method, conf, _ = match(
            "David Mateos", "1990-01-01", [("David Luiz", "1990-01-01", "TM1")])
        assert method == "given_name_only_dob"
        assert cand["player_id"] == "TM1"
        assert conf < 0.90

    @pytest.mark.parametrize(("asa", "tm"), [
        ("Maxi Urruti", "Maximiliano Urruti"),
        ("Michael Murillo", "Amir Murillo"),
        ("Hernan Lopez", "Hernan Lopez Munoz"),
        ("Alan Montes Castro", "Alan Montes"),
    ])
    def test_shared_surname_still_merges(self, asa, tm) -> None:
        _, method, conf, _ = match(asa, "1991-02-22", [(tm, "1991-02-22", "TM1")])
        assert method == "token_name_dob"
        assert conf == 0.90

    def test_second_surname_counts_as_a_surname(self) -> None:
        """Spanish and Portuguese names carry two, and the sources disagree
        about which one they record -- so every non-leading token qualifies,
        not just the last. That admits middle given names too; the rule buys
        recall for Iberian names at the cost of a narrower version of the
        problem it fixes, and the narrower version needs the shared token to
        sit mid-name on BOTH sides."""
        assert surname_tokens("carlos emiro garces torres") == {
            "emiro", "garces", "torres"}
        _, method, _, _ = match(
            "Emiro Garces", "1999-01-01",
            [("Carlos Emiro Garces Torres", "1999-01-01", "TM1")])
        assert method == "token_name_dob"

    def test_leading_given_name_is_never_a_surname_candidate(self) -> None:
        assert "david" not in surname_tokens("david mateos")
        assert "juan" not in surname_tokens("juan david perez")


class TestNameOrderVariant:
    """ASA writes East Asian names surname-first; the redistribution does not.

    A positional surname rule alone would reject these, so the ordering
    convention is recognised on its own terms rather than pushed into a weaker
    tier. The evidence is stronger than a token match, not weaker: every token
    appears on both sides.
    """

    @pytest.mark.parametrize(("asa", "tm"), [
        ("Son Heung-Min", "Heung-min Son"),
        ("Hwang In-Beom", "In-beom Hwang"),
        ("Kim Moon-Hwan", "Moon-hwan Kim"),
    ])
    def test_reordered_name_is_merged(self, asa, tm) -> None:
        _, method, conf, _ = match(asa, "1992-07-08", [(tm, "1992-07-08", "TM1")])
        assert method == "name_order_dob"
        assert conf == 0.95
        assert method in AUTO_ACCEPT

    def test_extra_token_is_not_a_reordering(self) -> None:
        """A superset is a token match, judged on its surname like any other."""
        _, method, _, _ = match(
            "Nuno Coelho", "1986-01-01",
            [("Nuno Andre Coelho", "1986-01-01", "TM1")])
        assert method == "token_name_dob"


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


class TestAcceptPolicy:
    """Fuzzy and name-only tiers propose; they never merge.

    Measured at 75% and 100% wrong in the Phase 3 sampled review. A candidate
    at that error rate is not coverage, so the matcher records it with its
    evidence and stops. Only a human verdict promotes it.
    """

    def test_fuzzy_is_a_proposal_not_a_match(self) -> None:
        cand, method, conf, _ = match(
            "Marc Pelosi", "1993-03-05", [("Marcao", "1993-03-05", "TM1")])
        assert method == "fuzzy_name_dob"
        assert method not in AUTO_ACCEPT
        assert cand is not None, "the candidate is still surfaced for review"
        assert conf == 0.75

    def test_name_only_is_a_proposal_not_a_match(self) -> None:
        _, method, _, _ = match(
            "Dominic Oduro", None, [("Dominic Oduro", "1985-08-13", "TM1")])
        assert method == "name_only_unique"
        assert method not in AUTO_ACCEPT

    def test_config_accept_policy_matches_this_module(self) -> None:
        """The policy lives in config; these tests would be vacuous if it drifted."""
        from src.utils.config import load_config
        cfg = load_config(None)
        assert set(cfg.require("entity_resolution", "auto_accept_methods")) == AUTO_ACCEPT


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
