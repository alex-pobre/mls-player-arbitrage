"""Unit tests for the Phase 4 feature layer, on constructed data.

These test the arithmetic and the leakage-prevention rules where they can be
checked exactly: a per-90 rate against a hand-computed value, a lag against a
known previous season, an age peak against a curve that changes halfway through
the panel. The tests that check the real artifact live in
``test_model_frame.py``; both are needed, because a rule that holds on six rows
of fixture data can still be wired up wrong.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import performance, trajectory


# --------------------------------------------------------------------------
# per-90 rates
# --------------------------------------------------------------------------

class TestPerNinety:
    def test_rate_is_per_ninety_minutes_not_per_appearance(self) -> None:
        got = performance._per90(pd.Series([10.0]), pd.Series([1800.0]))
        assert got.iloc[0] == pytest.approx(0.5)

    def test_zero_minutes_is_null_not_infinity(self) -> None:
        """A player with no minutes has no rate. Dividing anyway would put an
        infinity into the feature matrix that only fails much later."""
        got = performance._per90(pd.Series([3.0]), pd.Series([0.0]))
        assert pd.isna(got.iloc[0])

    def test_ratio_of_zero_denominator_is_null(self) -> None:
        got = performance._safe_ratio(pd.Series([1.0]), pd.Series([0.0]))
        assert pd.isna(got.iloc[0])


class TestGoalsAdded:
    def _long(self, actions, value=1.0, minutes=900.0):
        return pd.DataFrame({
            "player_id": ["P"] * len(actions),
            "season": [2020] * len(actions),
            "action_type": list(actions),
            "goals_added_above_avg": [value] * len(actions),
            "minutes_played": [minutes] * len(actions),
        })

    def test_minutes_are_taken_once_not_summed_over_action_rows(self) -> None:
        """The long table repeats the same season minutes on all six rows.
        Summing them would divide by six times the real denominator."""
        ga = self._long(performance.GA_ACTIONS, value=1.0, minutes=900.0)
        out = performance.goals_added(ga, performance.GA_ACTIONS, prefix="ga_")
        # 1.0 over 900 minutes is 0.1 per 90, per action; six of them total 0.6.
        assert out["ga_passing_p90"].iloc[0] == pytest.approx(0.1)
        assert out["ga_total_p90"].iloc[0] == pytest.approx(0.6)

    def test_an_unknown_action_type_fails_loudly(self) -> None:
        """The feature set is enumerated. A seventh action type ASA adds should
        break the build, not silently widen the matrix."""
        ga = self._long(("Dribbling", "Teleporting"))
        with pytest.raises(ValueError, match="unrecognised goals-added action"):
            performance.goals_added(ga, performance.GA_ACTIONS, prefix="ga_")

    def test_a_missing_action_type_yields_null_not_zero(self) -> None:
        """Absent is not zero: zero says 'added no value dribbling', null says
        'we have no dribbling row for him'."""
        ga = self._long(("Passing",))
        out = performance.goals_added(ga, performance.GA_ACTIONS, prefix="ga_")
        assert pd.isna(out["ga_dribbling_p90"].iloc[0])
        assert out["ga_passing_p90"].iloc[0] == pytest.approx(0.1)


class TestPossessionAdjustment:
    def test_neutral_possession_leaves_the_rate_unchanged(self) -> None:
        frame = pd.DataFrame({"player_id": ["P"], "season": [2020],
                              "team_possession_proxy": [0.5],
                              "ga_interrupting_p90": [0.2]})
        out = performance.possession_adjust(frame)
        assert out["ga_interrupting_p90_padj"].iloc[0] == pytest.approx(0.2)

    def test_a_dominant_side_inflates_its_defenders_adjusted_rate(self) -> None:
        """60% possession leaves 40% of the match to defend in, so the same raw
        rate represents more per opportunity."""
        frame = pd.DataFrame({"player_id": ["P"], "season": [2020],
                              "team_possession_proxy": [0.6],
                              "ga_interrupting_p90": [0.2]})
        out = performance.possession_adjust(frame)
        assert out["ga_interrupting_p90_padj"].iloc[0] == pytest.approx(0.25)

    def test_null_possession_gives_null_adjustment(self) -> None:
        frame = pd.DataFrame({"player_id": ["P"], "season": [2020],
                              "team_possession_proxy": [np.nan],
                              "ga_interrupting_p90": [0.2]})
        assert pd.isna(performance.possession_adjust(frame)
                       ["ga_interrupting_p90_padj"].iloc[0])


# --------------------------------------------------------------------------
# trajectory -- the module where a leak is easiest to introduce
# --------------------------------------------------------------------------

def frame(seasons, values, player="P", column="metric"):
    f = pd.DataFrame({"player_id": [player] * len(seasons), "season": seasons,
                      column: values})
    return f.sort_values(["player_id", "season"]).reset_index(drop=True)


class TestLagDirection:
    def test_a_lag_returns_the_earlier_season(self) -> None:
        f = frame([2018, 2019, 2020], [1.0, 2.0, 3.0])
        got = trajectory.lag_within_player(f, "metric", 1)
        assert list(got) == [None, 1.0, 2.0] or (
            pd.isna(got.iloc[0]) and list(got.iloc[1:]) == [1.0, 2.0])

    def test_a_negative_shift_is_refused(self) -> None:
        """The single most dangerous line in the project. A `shift(-1)` produces
        a feature built from season T+1 and looks like plausible numbers."""
        f = frame([2018, 2019], [1.0, 2.0])
        with pytest.raises(ValueError, match="looks backwards"):
            trajectory.lag_within_player(f, "metric", -1)

    def test_unsorted_input_is_refused_rather_than_silently_wrong(self) -> None:
        f = pd.DataFrame({"player_id": ["P", "P"], "season": [2020, 2019],
                          "metric": [3.0, 2.0]})
        with pytest.raises(ValueError, match="not sorted"):
            trajectory.lag_within_player(f, "metric", 1)

    def test_a_lag_never_crosses_players(self) -> None:
        f = pd.concat([frame([2018, 2019], [1.0, 2.0], player="A"),
                       frame([2018, 2019], [10.0, 20.0], player="B")],
                      ignore_index=True)
        got = trajectory.lag_within_player(f, "metric", 1)
        assert pd.isna(got.iloc[0]) and pd.isna(got.iloc[2])
        assert got.iloc[3] == 10.0


class TestTrailingMean:
    def test_trailing_mean_excludes_the_current_season(self) -> None:
        """Otherwise the 'trend' is partly a copy of the level it is measured
        against, and a model gets the same information twice."""
        f = frame([2018, 2019, 2020], [1.0, 2.0, 30.0])
        got = trajectory.trailing_mean(f, "metric", 3)
        assert got.iloc[2] == pytest.approx(1.5)   # mean of 1 and 2, not of 30

    def test_window_is_bounded(self) -> None:
        f = frame([2016, 2017, 2018, 2019, 2020], [1.0, 1.0, 1.0, 1.0, 100.0])
        got = trajectory.trailing_mean(f, "metric", 2)
        assert got.iloc[4] == pytest.approx(1.0)


class TestHistory:
    def test_a_gap_is_carried_rather_than_spanned(self) -> None:
        """A player seen in 2017 and again in 2021 has no 'previous season'
        worth the name. The gap has to be visible."""
        f = frame([2017, 2021], [1.0, 2.0])
        f["minutes_played"] = [900, 900]
        out = trajectory.add_history(f)
        assert out["seasons_since_previous_observation"].iloc[1] == 4

    def test_career_minutes_exclude_the_current_season(self) -> None:
        f = frame([2018, 2019], [1.0, 2.0])
        f["minutes_played"] = [1000, 2000]
        out = trajectory.add_history(f)
        assert out["career_minutes_to_date"].iloc[0] == 0
        assert out["career_minutes_to_date"].iloc[1] == 1000

    def test_first_season_is_flagged(self) -> None:
        f = frame([2018, 2019], [1.0, 2.0])
        f["minutes_played"] = [900, 900]
        out = trajectory.add_history(f)
        assert bool(out["is_first_observed_season"].iloc[0]) is True
        assert bool(out["is_first_observed_season"].iloc[1]) is False


class TestExpandingPeakAge:
    """The peak may only reflect seasons strictly earlier than the row's own."""

    def _panel(self) -> pd.DataFrame:
        # Two eras with opposite peaks: through 2017 the 25-year-olds are best;
        # from 2018 the 31-year-olds are. A peak fitted on the whole panel would
        # let the later era's answer reach the earlier rows.
        #
        # The estimate is an expanding mean over ALL prior seasons, so it turns
        # over only once the later era outweighs the earlier one -- at 2019 it
        # has seen three early seasons and one late, and still says 25.
        rows = []
        for season in range(2015, 2025):
            late_era = season >= 2018
            for age, value in ((25.0, 0.0 if late_era else 1.0),
                               (31.0, 1.0 if late_era else 0.0)):
                for i in range(25):
                    rows.append({"player_id": f"P{season}{age}{i}", "season": season,
                                 "general_position": "CM",
                                 "age_at_league_year_end": age,
                                 "ga_total_p90": value,
                                 "gk_ga_total_p90": np.nan})
        return pd.DataFrame(rows).sort_values(
            ["player_id", "season"]).reset_index(drop=True)

    def test_early_rows_cannot_see_the_later_regime(self) -> None:
        panel = self._panel()
        peak = trajectory.expanding_peak_age(panel)
        early = peak[panel["season"] == 2019].dropna().unique()
        assert list(early) == [25.0], (
            "the 2019 peak was estimated from seasons after 2019")

    def test_the_estimate_moves_once_the_evidence_does(self) -> None:
        panel = self._panel()
        peak = trajectory.expanding_peak_age(panel)
        late = peak[panel["season"] == 2024].dropna().unique()
        assert list(late) == [31.0]

    def test_the_first_seasons_have_no_estimate_at_all(self) -> None:
        panel = self._panel()
        peak = trajectory.expanding_peak_age(panel)
        assert peak[panel["season"] == 2015].isna().all()

    def test_goalkeepers_are_scored_on_the_goalkeeper_metric(self) -> None:
        """The outfield column is null for keepers by design; without the
        coalesce the GK peak would be estimated from nothing."""
        panel = self._panel()
        panel["gk_ga_total_p90"] = panel["ga_total_p90"]
        panel["ga_total_p90"] = np.nan
        peak = trajectory.expanding_peak_age(panel)
        assert peak[panel["season"] == 2024].dropna().eq(31.0).all()
