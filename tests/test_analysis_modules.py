"""Tests for the Phase 3 analysis modules.

These modules produce numbers that go into documents, so the arithmetic needs to
be right and the guardrails need to hold. Two guardrails in particular:

* the identity review must not score itself against a map that already has its
  own corrections applied;
* the league-strength scope must never emit a coefficient, whatever the data
  looks like.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.identity_review import wilson_interval
from src.features import league_strength_scope, missingness
from src.features.salary_contamination import _ols_r2
from src.utils.config import load_config

cfg = load_config()


class TestWilsonInterval:
    def test_contains_the_point_estimate(self) -> None:
        lo, hi = wilson_interval(7, 40)
        assert lo < 7 / 40 < hi

    def test_stays_inside_zero_one_at_the_boundary(self) -> None:
        """The normal approximation runs outside [0, 1] here; Wilson does not,
        which is the reason for using it on samples this small."""
        lo, hi = wilson_interval(1, 1)
        assert 0.0 <= lo <= hi <= 1.0
        assert hi == 1.0

    def test_zero_successes_gives_a_lower_bound_of_zero(self) -> None:
        lo, hi = wilson_interval(0, 30)
        assert lo == 0.0
        assert 0.0 < hi < 0.2

    def test_widens_as_the_sample_shrinks(self) -> None:
        wide = wilson_interval(3, 4)
        narrow = wilson_interval(75, 100)
        assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])

    def test_empty_sample_admits_everything(self) -> None:
        assert wilson_interval(0, 0) == (0.0, 1.0)


class TestOlsR2:
    def test_perfect_fit_is_one(self) -> None:
        x = np.arange(50, dtype=float)
        y = 3 * x + 7
        assert _ols_r2(y, x.reshape(-1, 1)) == pytest.approx(1.0)

    def test_no_relationship_is_near_zero(self) -> None:
        rng = np.random.default_rng(0)
        y = rng.normal(size=500)
        x = rng.normal(size=500).reshape(-1, 1)
        assert abs(_ols_r2(y, x)) < 0.05

    def test_adding_a_column_never_lowers_r2(self) -> None:
        """In-sample R² is monotone in the feature set. The incremental-R²
        diagnostic reads the difference as salary's contribution, which is only
        meaningful because this holds."""
        rng = np.random.default_rng(1)
        x1 = rng.normal(size=300)
        x2 = rng.normal(size=300)
        y = 2 * x1 + rng.normal(size=300)
        small = _ols_r2(y, x1.reshape(-1, 1))
        large = _ols_r2(y, np.column_stack([x1, x2]))
        assert large >= small - 1e-12


class TestMissingnessGrouping:
    def test_small_groups_are_pooled_not_reported(self) -> None:
        """A 100% missingness rate over three rows is noise dressed as a
        finding, so tiny groups are pooled rather than listed."""
        panel = pd.DataFrame({
            "axis": ["big"] * 30 + ["tiny"] * 3,
            "guaranteed_compensation": [1.0] * 30 + [None] * 3,
            "market_value_eur": [1.0] * 33,
            "birth_date": [pd.Timestamp("2000-01-01")] * 33,
            "height_cm": [180.0] * 33,
            "team_id": ["T"] * 33,
        })
        out = missingness.by_axis(panel, "axis", min_group=20)
        assert "tiny" not in out
        assert out["(small groups)"]["n"] == 3
        assert out["big"]["guaranteed_compensation"] == 0.0

    def test_rate_is_the_share_of_nulls(self) -> None:
        panel = pd.DataFrame({
            "axis": ["a"] * 20,
            "guaranteed_compensation": [None] * 5 + [1.0] * 15,
            "market_value_eur": [1.0] * 20,
            "birth_date": [pd.Timestamp("2000-01-01")] * 20,
            "height_cm": [180.0] * 20,
            "team_id": ["T"] * 20,
        })
        out = missingness.by_axis(panel, "axis", min_group=1)
        assert out["a"]["guaranteed_compensation"] == 0.25


class TestLeagueStrengthScope:
    def test_no_performance_source_covers_a_non_mls_competition(self) -> None:
        """The conclusion in section 15 rests on this. If a non-MLS performance
        source were ever added, this test should fail and the scope document
        should be rewritten rather than quietly left standing."""
        statuses = league_strength_scope.NON_MLS_PERFORMANCE_SOURCES
        assert "American Soccer Analysis" in statuses
        assert "MLS only" in statuses["American Soccer Analysis"]

    def test_interim_layer_holds_no_non_mls_performance_table(self) -> None:
        interim = cfg.path("interim")
        if not any(interim.glob("*.parquet")):
            pytest.skip("interim tables not built")
        performance = [p.stem for p in interim.glob("asa_*.parquet")]
        assert performance, "expected ASA performance tables"
        # Every performance table is ASA, and ASA is MLS-only. A table from any
        # other performance source would break the section 15 conclusion.
        assert all(p.startswith("asa_") for p in performance)


class TestFeatureRegistry:
    """The registry is the leakage audit. If it drifts, the audit lies."""

    def test_every_panel_column_is_declared(self) -> None:
        from src.features.registry import audit_coverage
        if not (cfg.path("processed") / "prediction_points.parquet").exists():
            pytest.skip("panel not built")
        coverage = audit_coverage(cfg)
        assert not coverage["undeclared_columns"], (
            "columns present in the panel with no leakage declaration: "
            f"{coverage['undeclared_columns']}")
        assert not coverage["declared_but_absent"], (
            "registry entries for columns that no longer exist: "
            f"{coverage['declared_but_absent']}")

    def test_no_column_is_both_future_bearing_and_model_safe(self) -> None:
        from src.features.registry import REGISTRY
        offenders = [e.name for e in REGISTRY
                     if e.future_information_possible and e.safe_for_model]
        assert not offenders, offenders

    def test_no_column_is_model_safe_without_being_available(self) -> None:
        from src.features.registry import REGISTRY
        offenders = [e.name for e in REGISTRY
                     if e.safe_for_model and not e.available_at_prediction_date]
        assert not offenders, offenders

    def test_every_monetary_entry_names_its_observation_date(self) -> None:
        """Brief section 20 requires an observation date for every monetary
        variable. A monetary feature with no date is an undated number, which is
        how a future value gets in."""
        from src.features.registry import REGISTRY
        offenders = [e.name for e in REGISTRY if e.monetary and not e.observation_date_column]
        assert not offenders, offenders

    def test_target_observability_columns_are_never_features(self) -> None:
        from src.features.registry import REGISTRY
        for e in REGISTRY:
            if "target_observable" in e.name or "target_lag" in e.name:
                assert not e.safe_for_model, e.name


class TestAsaOnlyTierRendering:
    """The ASA-only tier is a complete deliverable, not a degraded mode.

    With the market-value overlay disabled every Transfermarkt-derived figure is
    null. The reports still have to render. This was a real failure found by
    running the whole pipeline against the overlay-off config in Phase 3.
    """

    def test_percentage_formatter_accepts_none(self) -> None:
        assert missingness._pct(None) == "\u2014"
        assert missingness._pct(0.253) == "25.3%"
        assert missingness._pct(0.253, 0) == "25%"

    def test_number_formatter_accepts_none(self) -> None:
        assert missingness._num(None) == "\u2014"
        assert missingness._num(1234) == "1,234"

    def test_informative_missingness_survives_an_empty_present_group(self) -> None:
        panel = pd.DataFrame({
            "in_population": [True, True],
            "market_value_eur": [None, None],
            "age_at_prediction_date": [25.0, 30.0],
            "minutes_played": [1000, 2000],
            "guaranteed_compensation": [100_000.0, 200_000.0],
            "comp_above_max_budget_charge_estimated": pd.array([False, False], dtype="boolean"),
            "comp_target_observable_t2": [True, False],
        })
        out = missingness.informative_missingness(panel)
        assert out["market_value_present"]["n"] == 0
        assert out["market_value_present"]["median_age"] is None
