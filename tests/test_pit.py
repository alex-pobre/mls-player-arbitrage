"""Tests for the point-in-time primitives.

The brief's single most important test (section 42) is that a value from season
T+1 cannot reach the features for a prediction made at T. That property lives
in these functions, so it is asserted here on fixtures where the expected
answer is obvious by inspection, and again in ``test_pipeline_outputs.py``
against the real panel.

The window-boundary cases are the subtle ones. ``01-01`` opens a window that
stays open for months, so it must NOT be treated as knowable at 1 February;
``12-31`` closes a calendar year, so it must be. Getting those two backwards is
the exact failure this file exists to prevent.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.features.pit import (
    AMBIGUOUS, FUTURE, KNOWN,
    WindowCalendar, asof_join, classify_against_date, prediction_date,
    resolve_event_interval,
)
from src.utils.config import load_config

cfg = load_config()
RULES = cfg.require("prediction", "boundary_interval_rules")


@pytest.fixture(scope="module")
def calendar() -> WindowCalendar:
    return WindowCalendar.from_config(cfg)


class TestPredictionDate:
    def test_is_first_february_of_following_year(self) -> None:
        assert prediction_date(cfg, 2023) == pd.Timestamp("2024-02-01")
        assert prediction_date(cfg, 2015) == pd.Timestamp("2016-02-01")

    def test_strictly_after_the_feature_season(self) -> None:
        for season in range(2015, 2026):
            assert prediction_date(cfg, season) > pd.Timestamp(f"{season}-12-31")


class TestWindowCalendar:
    def test_sourced_year_returns_published_dates(self, calendar) -> None:
        assert calendar.open(2024, "primary") == pd.Timestamp("2024-01-31")
        assert calendar.close(2024, "primary") == pd.Timestamp("2024-04-23")

    def test_unsourced_year_falls_back_conservatively(self, calendar) -> None:
        """A missing year must widen the ambiguity band, never narrow it.

        2016's primary window could not be sourced; the fallback close is the
        widest observed across all seasons, so an event in 2016 can only be
        classified as *less* certainly known, never more.
        """
        assert calendar.open(2016, "primary") is None
        assert calendar.close(2016, "primary") == pd.Timestamp("2016-06-01")
        assert calendar.close(2016, "primary") >= max(
            calendar.close(y, "primary") for y in (2023, 2024, 2025)
        ).replace(year=2016)

    def test_unsourced_years_are_reported(self, calendar) -> None:
        assert 2016 in calendar.unsourced_years()

    def test_covid_amended_2021_window_is_the_operative_one(self, calendar) -> None:
        """FIFA moved the 2021 window from 02-10/05-04 to 03-10/06-01."""
        assert calendar.open(2021, "primary") == pd.Timestamp("2021-03-10")


class TestResolveEventInterval:
    def _resolve(self, dates, precision, calendar):
        return resolve_event_interval(
            pd.Series(pd.to_datetime(dates)), pd.Series(precision), calendar, RULES
        )

    def test_day_precision_collapses_to_a_point(self, calendar) -> None:
        out = self._resolve(["2023-03-14"], ["day"], calendar)
        assert out.loc[0, "event_earliest"] == out.loc[0, "event_latest"]
        assert out.loc[0, "interval_days"] == 0

    def test_january_first_expands_to_the_primary_window_close(self, calendar) -> None:
        """01-01 opens the window; the event may fall anywhere inside it."""
        out = self._resolve(["2024-01-01"], ["window_boundary"], calendar)
        assert out.loc[0, "event_earliest"] == pd.Timestamp("2024-01-01")
        assert out.loc[0, "event_latest"] == pd.Timestamp("2024-04-23")
        assert out.loc[0, "interval_days"] > 100

    def test_december_thirty_first_stays_exact(self, calendar) -> None:
        """12-31 closes the calendar year. MLS contracts run to that date, so
        the departure takes effect then -- it is not an open-ended window."""
        out = self._resolve(["2023-12-31"], ["window_boundary"], calendar)
        assert out.loc[0, "event_earliest"] == pd.Timestamp("2023-12-31")
        assert out.loc[0, "event_latest"] == pd.Timestamp("2023-12-31")
        assert out.loc[0, "interval_days"] == 0

    def test_june_thirtieth_expands_to_the_secondary_window(self, calendar) -> None:
        out = self._resolve(["2024-06-30"], ["window_boundary"], calendar)
        assert out.loc[0, "event_latest"] == pd.Timestamp("2024-08-31")

    def test_boundary_month_day_on_a_day_precision_row_is_untouched(self, calendar) -> None:
        """Precision, not the calendar date, decides. A move genuinely recorded
        on 1 January with day precision is a point event."""
        out = self._resolve(["2024-01-01"], ["day"], calendar)
        assert out.loc[0, "interval_days"] == 0

    def test_interval_is_never_negative(self, calendar) -> None:
        out = self._resolve(
            ["2024-01-01", "2024-06-30", "2024-12-31", "2019-08-05"],
            ["window_boundary"] * 3 + ["day"], calendar,
        )
        assert (out["interval_days"] >= 0).all()


class TestClassifyAgainstDate:
    def _classify(self, dates, precision, calendar, as_of):
        iv = resolve_event_interval(
            pd.Series(pd.to_datetime(dates)), pd.Series(precision), calendar, RULES
        )
        return classify_against_date(iv, pd.Timestamp(as_of))

    def test_past_day_event_is_known(self, calendar) -> None:
        got = self._classify(["2023-08-05"], ["day"], calendar, "2024-02-01")
        assert got.iloc[0] == KNOWN

    def test_future_day_event_is_future(self, calendar) -> None:
        got = self._classify(["2024-08-05"], ["day"], calendar, "2024-02-01")
        assert got.iloc[0] == FUTURE

    def test_january_first_of_the_prediction_year_is_ambiguous(self, calendar) -> None:
        """THE decision this module exists to make.

        A transfer stamped 2024-01-01 could have happened on 2 January or on
        20 April; the 2024 primary window ran to 23 April. At a 2024-02-01
        prediction date neither "known" nor "future" is defensible.
        """
        got = self._classify(["2024-01-01"], ["window_boundary"], calendar, "2024-02-01")
        assert got.iloc[0] == AMBIGUOUS

    def test_december_thirty_first_of_the_prior_year_is_known(self, calendar) -> None:
        """The counterpart decision: a closing boundary one month earlier is
        decidable, and must not be swept into the same bucket as 01-01."""
        got = self._classify(["2023-12-31"], ["window_boundary"], calendar, "2024-02-01")
        assert got.iloc[0] == KNOWN

    def test_january_first_of_a_later_year_is_future(self, calendar) -> None:
        got = self._classify(["2026-01-01"], ["window_boundary"], calendar, "2024-02-01")
        assert got.iloc[0] == FUTURE

    def test_january_first_of_an_earlier_year_is_known(self, calendar) -> None:
        got = self._classify(["2022-01-01"], ["window_boundary"], calendar, "2024-02-01")
        assert got.iloc[0] == KNOWN

    def test_event_on_the_prediction_date_itself_is_known(self, calendar) -> None:
        got = self._classify(["2024-02-01"], ["day"], calendar, "2024-02-01")
        assert got.iloc[0] == KNOWN


class TestAsofJoin:
    @staticmethod
    def _frames():
        left = pd.DataFrame({
            "player_id": ["p1", "p1", "p2"],
            "prediction_date": pd.to_datetime(["2024-02-01", "2023-02-01", "2024-02-01"]),
        })
        right = pd.DataFrame({
            "player_id": ["p1", "p1", "p1", "p2"],
            "date": pd.to_datetime(["2022-12-15", "2023-12-12", "2024-06-13", "2020-01-01"]),
            "market_value_in_eur": [1_000_000, 2_000_000, 9_000_000, 500_000],
        })
        return left, right

    def _join(self):
        left, right = self._frames()
        return asof_join(
            left, right,
            left_on="prediction_date", right_on="date",
            by="player_id", suffix="mv",
            value_columns=["market_value_in_eur"],
        ).set_index(["player_id", "prediction_date"])

    def test_takes_the_latest_observation_at_or_before_the_date(self) -> None:
        out = self._join()
        assert out.loc[("p1", pd.Timestamp("2024-02-01")), "market_value_in_eur"] == 2_000_000

    def test_never_takes_a_later_observation(self) -> None:
        """The 2024-06-13 valuation is four months after the prediction date and
        must not appear anywhere in the joined output."""
        out = self._join()
        assert 9_000_000 not in set(out["market_value_in_eur"].dropna())

    def test_earlier_prediction_date_sees_only_earlier_data(self) -> None:
        out = self._join()
        assert out.loc[("p1", pd.Timestamp("2023-02-01")), "market_value_in_eur"] == 1_000_000

    def test_records_the_observation_date_and_staleness(self) -> None:
        out = self._join()
        row = out.loc[("p1", pd.Timestamp("2024-02-01"))]
        assert row["mv_observed_at"] == pd.Timestamp("2023-12-12")
        assert row["mv_staleness_days"] == 51

    def test_stale_carry_forward_is_visible_not_silent(self) -> None:
        """p2's only valuation is from 2020. The value is carried forward, but
        the staleness column makes that unmistakable downstream."""
        out = self._join()
        assert out.loc[("p2", pd.Timestamp("2024-02-01")), "mv_staleness_days"] > 1400

    def test_unlisted_columns_are_not_carried_over(self) -> None:
        left, right = self._frames()
        right = right.assign(secret_future_column=1)
        out = asof_join(
            left, right,
            left_on="prediction_date", right_on="date",
            by="player_id", suffix="mv",
            value_columns=["market_value_in_eur"],
        )
        assert "secret_future_column" not in out.columns
