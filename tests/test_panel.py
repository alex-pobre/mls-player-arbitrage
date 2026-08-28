"""Tests for panel assembly and the roster-status proxies.

Unit tests on fixtures where the right answer is obvious. The same properties
are asserted against the real built panel in ``test_pipeline_outputs.py``; both
are needed, because a fixture cannot catch a join that silently drops rows at
scale and a scale test cannot pin down *why* a value is wrong.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.features import roster_status
from src.utils.config import load_config

cfg = load_config()


class TestAgeAt:
    def test_computes_years_between_two_dates(self) -> None:
        got = roster_status.age_at(
            pd.Series(pd.to_datetime(["2000-01-01"])),
            pd.Series(pd.to_datetime(["2024-01-01"])),
        )
        assert got.iloc[0] == pytest.approx(24.0, abs=0.02)

    def test_missing_birth_date_propagates_as_null(self) -> None:
        got = roster_status.age_at(
            pd.Series([pd.NaT]), pd.Series(pd.to_datetime(["2024-01-01"])))
        assert pd.isna(got.iloc[0])


class TestFirstObservedSeason:
    def test_takes_the_earliest_season_per_player(self) -> None:
        perf = pd.DataFrame({
            "player_id": ["a", "a", "b"],
            "season": [2019, 2017, 2023],
        })
        got = roster_status.first_observed_season(perf)
        assert got["a"] == 2017
        assert got["b"] == 2023

    def test_is_backward_looking_when_input_is_filtered(self) -> None:
        """The whole legitimacy of the U22 derivation rests on this: given only
        seasons at or before the prediction date, the result cannot encode a
        future season."""
        perf = pd.DataFrame({"player_id": ["a", "a"], "season": [2019, 2025]})
        got = roster_status.first_observed_season(perf[perf["season"] <= 2021])
        assert got["a"] == 2019


def _panel(**overrides) -> pd.DataFrame:
    base = {
        "player_id": ["p1"],
        "player_name": ["Test Player"],
        "season": [2023],
        "birth_date": pd.to_datetime(["2002-06-01"]),
        "guaranteed_compensation": [200_000.0],
        "team_id": ["T1"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


class TestHighEarner:
    def test_above_the_published_max_charge_is_flagged(self) -> None:
        """2023's published Maximum Salary Budget Charge is $651,250."""
        got = roster_status.derive_above_max_budget_charge(
            cfg, _panel(guaranteed_compensation=[700_000.0]))
        assert bool(got.iloc[0])

    def test_below_the_max_charge_is_not_flagged(self) -> None:
        got = roster_status.derive_above_max_budget_charge(
            cfg, _panel(guaranteed_compensation=[600_000.0]))
        assert not bool(got.iloc[0])

    def test_threshold_moves_with_the_season(self) -> None:
        """$550,000 clears the 2019 charge ($530,000) but not the 2023 one."""
        two = _panel(season=[2019, 2023], player_id=["p1", "p2"],
                     player_name=["A", "B"],
                     birth_date=pd.to_datetime(["2000-01-01", "2000-01-01"]),
                     guaranteed_compensation=[550_000.0, 550_000.0],
                     team_id=["T1", "T1"])
        got = roster_status.derive_above_max_budget_charge(cfg, two)
        assert bool(got.iloc[0]) and not bool(got.iloc[1])

    def test_missing_compensation_is_null_not_false(self) -> None:
        got = roster_status.derive_above_max_budget_charge(
            cfg, _panel(guaranteed_compensation=[None]))
        assert pd.isna(got.iloc[0])

    def test_season_without_a_sourced_charge_is_null(self) -> None:
        """No interpolation. An unsourced season stays unsourced rather than
        acquiring a fabricated threshold."""
        got = roster_status.derive_above_max_budget_charge(
            cfg, _panel(season=[2011], guaranteed_compensation=[9_000_000.0]))
        assert pd.isna(got.iloc[0])


class TestU22Eligible:
    @staticmethod
    def _first_seen(mapping: dict[str, int]) -> pd.Series:
        return pd.Series(mapping)

    def test_young_player_in_his_first_mls_season_is_eligible(self) -> None:
        panel = _panel(season=[2023], birth_date=pd.to_datetime(["2002-06-01"]))
        got = roster_status.derive_u22_eligible(
            cfg, panel, self._first_seen({"p1": 2023}))
        assert bool(got.iloc[0])

    def test_same_player_in_a_later_season_is_not_eligible(self) -> None:
        """Eligibility attaches to the first MLS season, so a returning player
        does not re-qualify."""
        panel = _panel(season=[2024], birth_date=pd.to_datetime(["2002-06-01"]))
        got = roster_status.derive_u22_eligible(
            cfg, panel, self._first_seen({"p1": 2023}))
        assert not bool(got.iloc[0])

    def test_age_is_evaluated_at_the_league_year_end(self) -> None:
        """The published rule is "22 or younger in the League Year", which puts
        the boundary at 31 December, not at a mid-season date.

        Born 15 January 2001: 22.96 at the end of the 2023 League Year, so
        eligible. Born 15 December 2000: 23.04, so not. A mid-season reference
        date would have called both of them 22 and flipped the second case.
        """
        younger = _panel(season=[2023], birth_date=pd.to_datetime(["2001-01-15"]))
        assert bool(roster_status.derive_u22_eligible(
            cfg, younger, self._first_seen({"p1": 2023})).iloc[0])

        older = _panel(season=[2023], birth_date=pd.to_datetime(["2000-12-15"]))
        assert not bool(roster_status.derive_u22_eligible(
            cfg, older, self._first_seen({"p1": 2023})).iloc[0])

    def test_seasons_before_the_initiative_are_null_not_false(self) -> None:
        """The U22 Initiative began in 2021. Before that the concept did not
        exist, which is different from a player failing to qualify."""
        panel = _panel(season=[2019], birth_date=pd.to_datetime(["1999-01-01"]))
        got = roster_status.derive_u22_eligible(
            cfg, panel, self._first_seen({"p1": 2019}))
        assert pd.isna(got.iloc[0])

    def test_missing_birth_date_is_null(self) -> None:
        panel = _panel(season=[2023], birth_date=[pd.NaT])
        got = roster_status.derive_u22_eligible(
            cfg, panel, self._first_seen({"p1": 2023}))
        assert pd.isna(got.iloc[0])

    def test_derivation_uses_no_contract_fields(self) -> None:
        """The Phase 1 contradiction this function exists to resolve: the
        proposed derivation needed contract timing, which the project has
        banned and does not possess. Only these inputs may appear."""
        panel = _panel(season=[2023], birth_date=pd.to_datetime(["2002-06-01"]))
        got = roster_status.derive_u22_eligible(
            cfg, panel[["player_id", "season", "birth_date"]],
            self._first_seen({"p1": 2023}))
        assert bool(got.iloc[0])


class TestHighEarnerValidation:
    def test_recall_counts_only_players_present_in_the_panel(self) -> None:
        panel = pd.DataFrame({
            "player_id": ["p1"], "player_name": ["Lionel Messi"],
            "season": [2024], "team_id": ["T1"],
            "guaranteed_compensation": [20_000_000.0],
            "comp_above_max_budget_charge_estimated": pd.array([True], dtype="boolean"),
        })
        res = roster_status.validate_above_max_budget_charge(cfg, panel)
        assert res["known_dp_found_in_panel"] == 1
        assert res["known_dp_recall"] == 1.0

    def test_missing_flag_counts_as_a_failure(self) -> None:
        panel = pd.DataFrame({
            "player_id": ["p1"], "player_name": ["Lionel Messi"],
            "season": [2024], "team_id": ["T1"],
            "guaranteed_compensation": [None],
            "comp_above_max_budget_charge_estimated": pd.array([None], dtype="boolean"),
        })
        res = roster_status.validate_above_max_budget_charge(cfg, panel)
        assert res["known_dp_recall"] == 0.0

    def test_over_identification_against_the_dp_limit_is_reported(self) -> None:
        """More than three flagged players at one club in one season cannot all
        be Designated Players. The count is the measured gap between the proxy
        and the designation it is often mistaken for."""
        n = 5
        panel = pd.DataFrame({
            "player_id": [f"p{i}" for i in range(n)],
            "player_name": [f"P{i}" for i in range(n)],
            "season": [2023] * n,
            "team_id": ["T1"] * n,
            "guaranteed_compensation": [1_000_000.0] * n,
            "comp_above_max_budget_charge_estimated": pd.array([True] * n, dtype="boolean"),
        })
        res = roster_status.validate_above_max_budget_charge(cfg, panel)
        assert res["club_seasons_over_dp_limit"] == 1
        assert res["max_flagged_in_one_club_season"] == n
