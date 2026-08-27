"""Tests for player-name normalisation.

The cases here are drawn from name variation actually observed between American
Soccer Analysis and the Transfermarkt redistribution, not invented.
"""

from __future__ import annotations

import pytest

from src.utils.naming import (
    name_similarity,
    normalize_name,
    significant_tokens,
    strip_accents,
)


class TestStripAccents:
    @pytest.mark.parametrize(("raw", "expected"), [
        ("Nélson", "Nelson"),
        ("Sjöberg", "Sjoberg"),
        ("Ureña", "Urena"),
        ("Jørgen", "Jorgen"),      # Nordic slashed o decomposes to nothing under NFKD
        ("Nøss", "Noss"),
        ("Þór", "THor"),
        ("Ødegaard", "Odegaard"),
        ("Đorđević", "Dordevic"),
        ("plain", "plain"),
    ])
    def test_diacritics_removed(self, raw: str, expected: str) -> None:
        assert strip_accents(raw) == expected

    def test_empty(self) -> None:
        assert strip_accents("") == ""


class TestNormalizeName:
    @pytest.mark.parametrize(("raw", "expected"), [
        ("Nélson Haedo Valdez", "nelson haedo valdez"),
        ("Josh  O'Neill", "josh o neill"),
        ("Jean-Pierre Rhyne", "jean pierre rhyne"),
        ("Marco Ureña", "marco urena"),
        ("  Extra   Space  ", "extra space"),
    ])
    def test_canonical_form(self, raw: str, expected: str) -> None:
        assert normalize_name(raw) == expected

    @pytest.mark.parametrize("suffix", ["Jr.", "Jr", "JR", "III", "Sr."])
    def test_generational_suffixes_dropped(self, suffix: str) -> None:
        assert normalize_name(f"Kenny Smith {suffix}") == "kenny smith"

    def test_none_and_empty(self) -> None:
        assert normalize_name(None) == ""
        assert normalize_name("") == ""

    def test_idempotent(self) -> None:
        once = normalize_name("Nélson Haedo Valdez Jr.")
        assert normalize_name(once) == once


class TestSignificantTokens:
    def test_short_tokens_and_particles_excluded(self) -> None:
        # "van" and "der" are particles; "de" is both short and a particle.
        assert significant_tokens("van der beek") == {"beek"}

    def test_long_tokens_kept(self) -> None:
        assert significant_tokens("nelson haedo valdez") == {"nelson", "haedo", "valdez"}

    def test_min_len_respected(self) -> None:
        assert significant_tokens("john doe", min_len=3) == {"john", "doe"}
        assert significant_tokens("john doe", min_len=4) == {"john"}

    def test_particle_never_sole_evidence(self) -> None:
        """A shared particle must not be enough to link two different people."""
        a = significant_tokens(normalize_name("Juan de la Cruz"))
        b = significant_tokens(normalize_name("Pedro de la Fuente"))
        assert not (a & b)


class TestNameSimilarity:
    @pytest.mark.parametrize(("a", "b"), [
        ("josh yaro", "joshua yaro"),
        ("maxi urruti", "maximiliano urruti"),
        ("nelson haedo valdez", "nelson valdez"),
        ("john stiven mendoza", "stiven mendoza"),
    ])
    def test_short_forms_score_high(self, a: str, b: str) -> None:
        """Observed ASA/Transfermarkt short-form pairs must clear the fuzzy tier."""
        assert name_similarity(a, b) >= 0.72

    @pytest.mark.parametrize(("a", "b"), [
        ("kevin smith", "brian jones"),
        ("carlos vela", "diego rossi"),
    ])
    def test_different_people_score_low(self, a: str, b: str) -> None:
        assert name_similarity(a, b) < 0.6

    def test_identical(self) -> None:
        assert name_similarity("marco urena", "marco urena") == 1.0

    def test_empty_inputs(self) -> None:
        assert name_similarity("", "anything") == 0.0
        assert name_similarity("anything", "") == 0.0

    def test_symmetric(self) -> None:
        a, b = "maxi urruti", "maximiliano urruti"
        assert name_similarity(a, b) == pytest.approx(name_similarity(b, a))

    def test_bounded(self) -> None:
        for a, b in [("a", "b"), ("josh yaro", "joshua yaro"), ("", "")]:
            assert 0.0 <= name_similarity(a, b) <= 1.0
