"""Tests for interim table construction.

Two things are load-bearing here:

* ``team_id`` arrives as a *list* when a player changed clubs mid-season, and
  that must never be flattened into a false single-club attribution.
* Snapshot and career-spanning columns must be removed at the interim boundary,
  not left for a later phase to remember to exclude.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.build_interim import TM_PLAYER_SAFE_COLUMNS, _normalize_team_id


class TestNormalizeTeamId:
    def test_single_club_season_keeps_attribution(self) -> None:
        df = pd.DataFrame({"player_id": ["a"], "team_id": ["T1"]})
        out = _normalize_team_id(df)
        assert out.loc[0, "team_id"] == "T1"
        assert out.loc[0, "team_ids"] == "T1"
        assert out.loc[0, "n_teams"] == 1
        assert not out.loc[0, "multi_club_season"]

    def test_multi_club_season_has_no_single_attribution(self) -> None:
        """The list order is not documented as chronological, so picking one
        club would invent an attribution. team_id must be NULL instead."""
        df = pd.DataFrame({"player_id": ["a"], "team_id": [["T1", "T2"]]})
        out = _normalize_team_id(df)
        assert pd.isna(out.loc[0, "team_id"])
        assert out.loc[0, "team_ids"] == "T1,T2"
        assert out.loc[0, "n_teams"] == 2
        assert bool(out.loc[0, "multi_club_season"])

    def test_null_team_id(self) -> None:
        df = pd.DataFrame({"player_id": ["a"], "team_id": [None]})
        out = _normalize_team_id(df)
        assert pd.isna(out.loc[0, "team_id"])
        assert out.loc[0, "n_teams"] == 0
        assert not out.loc[0, "multi_club_season"]

    def test_mixed_frame(self) -> None:
        df = pd.DataFrame({
            "player_id": ["a", "b", "c"],
            "team_id": ["T1", ["T2", "T3"], "T4"],
        })
        out = _normalize_team_id(df)
        assert list(out["n_teams"]) == [1, 2, 1]
        assert list(out["multi_club_season"]) == [False, True, False]
        assert out["team_id"].isna().sum() == 1

    def test_result_is_hashable_for_dedup(self) -> None:
        """The original list column made drop_duplicates raise TypeError."""
        df = pd.DataFrame({
            "player_id": ["a", "a"],
            "season": [2023, 2023],
            "team_id": [["T1", "T2"], ["T1", "T2"]],
        })
        out = _normalize_team_id(df).drop_duplicates(subset=["player_id", "season"])
        assert len(out) == 1

    def test_no_team_id_column_is_a_noop(self) -> None:
        df = pd.DataFrame({"player_id": ["a"]})
        assert _normalize_team_id(df).equals(df)

    def test_empty_frame(self) -> None:
        df = pd.DataFrame({"player_id": [], "team_id": []})
        assert _normalize_team_id(df).empty


class TestTransfermarktColumnWhitelist:
    """Snapshot fields encode information from after the prediction date.

    ``highest_market_value_in_eur`` is close to a labelled answer for the
    target, so the whitelist is a leakage control, not tidiness.
    """

    @pytest.mark.parametrize("banned", [
        "market_value_in_eur",
        "highest_market_value_in_eur",
        "international_caps",
        "international_goals",
        "contract_expiration_date",
        "current_club_id",
        "current_club_name",
        "current_club_domestic_competition_id",
        "last_season",
        "agent_name",
    ])
    def test_snapshot_fields_excluded(self, banned: str) -> None:
        assert banned not in TM_PLAYER_SAFE_COLUMNS

    @pytest.mark.parametrize("required", [
        "player_id", "name", "date_of_birth",
        "country_of_citizenship", "position", "sub_position",
    ])
    def test_stable_biography_retained(self, required: str) -> None:
        assert required in TM_PLAYER_SAFE_COLUMNS
