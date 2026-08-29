"""Tests for the Phase 6 evaluation layer.

The expensive mistakes here are not wrong metrics — a wrong hit rate is visible
— but wrong *populations*. A backtest that ranks only the players whose outcome
was later recorded, or a residual fitted on a season it then scores, produces a
number that looks like skill and is an artefact. Each of those has a test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation import oos
from src.models import design, diagnostics
from src.utils.config import load_config

cfg = load_config()
PANEL = cfg.path("processed") / "oos_predictions.parquet"

requires_panel = pytest.mark.skipif(
    not PANEL.exists(),
    reason="OOS panel not built -- run python -m src.evaluation.oos",
)


def _frame(seasons=range(2015, 2024), per_season=40) -> pd.DataFrame:
    """A small model frame with the columns the evaluation layer needs."""
    rng = np.random.default_rng(7)
    rows = []
    for season in seasons:
        for i in range(per_season):
            comp = float(rng.lognormal(12.0, 0.8))
            rows.append({
                "player_id": f"p{i:03d}",
                "season": season,
                "player_name": f"Player {i}",
                "in_population": True,
                "is_goalkeeper": i % 13 == 0,
                "general_position": ["CB", "FB", "CM", "W", "ST"][i % 5],
                "horizon_reached_t2": True,
                "guaranteed_compensation": comp,
                # Deliberately incomplete, like the real one.
                "market_value_eur": float(rng.lognormal(13.0, 1.0)) if i % 3 else None,
                "minutes_played": float(rng.integers(500, 3000)),
                "age_at_league_year_end": float(rng.integers(18, 35)),
                "ga_total_p90": float(rng.normal(0, 0.2)),
                "target_log_comp_t2": np.log1p(comp) + float(rng.normal(0.2, 0.3)),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# the population the models predict on
# --------------------------------------------------------------------------

class TestPredictionPopulation:
    def test_the_universe_keeps_players_whose_outcome_was_never_recorded(self) -> None:
        """The whole point. A club at the prediction date cannot filter on an
        outcome two years away, and §10.3 established that whether an outcome
        gets recorded is correlated with the outcome itself."""
        frame = _frame()
        frame.loc[frame.index[:50], "target_log_comp_t2"] = np.nan
        pool = oos.universe(frame)
        assert pool["target_log_comp_t2"].isna().any(), (
            "ranking only labelled rows selects the population on a property "
            "correlated with the outcome being measured")

    def test_goalkeepers_are_excluded_and_the_exclusion_is_visible(self) -> None:
        frame = _frame()
        pool = oos.universe(frame)
        assert not pool["is_goalkeeper"].astype(bool).any()
        assert len(pool) < len(frame), "the exclusion should cost rows, not zero"

    def test_out_of_population_rows_never_enter(self) -> None:
        frame = _frame()
        frame.loc[frame.index[:20], "in_population"] = False
        pool = oos.universe(frame)
        expected = frame[frame["in_population"].astype(bool)
                         & ~frame["is_goalkeeper"].astype(bool)]
        assert len(pool) == len(expected)
        assert pool["in_population"].astype(bool).all()


class TestPredictionMatrix:
    def test_it_produces_the_designs_columns_for_rows_the_design_did_not_select(self) -> None:
        """The fitting population and the prediction population differ, so the
        two matrices are built from different rows and must still line up."""
        frame = _frame()
        d = design.build(frame, "target_log_comp_t2", goalkeepers="exclude")
        extra = oos.universe(frame).head(25)
        X = design.prediction_matrix(d, extra)
        assert list(X.columns) == d.numeric + d.categorical
        assert len(X) == 25

    def test_numeric_columns_become_float_with_real_nans(self) -> None:
        """Nullable Int64 and boolean propagate a pd.NA that scikit-learn cannot
        see. One coercion, in one place, or the two matrices diverge silently."""
        frame = _frame()
        d = design.build(frame, "target_log_comp_t2", goalkeepers="exclude")
        X = design.prediction_matrix(d, oos.universe(frame).head(10))
        assert all(X[c].dtype == "float64" for c in d.numeric)


class TestDesignCarriesItsOwnSourceRows:
    def test_build_attaches_frame_view_aligned_with_the_matrix(self) -> None:
        """It was the caller's job until a second consumer forgot, and got a
        naive baseline fitted on a column of NaN."""
        frame = _frame()
        d = design.build(frame, "target_log_comp_t2", goalkeepers="exclude")
        assert d.frame_view is not None
        assert len(d.frame_view) == len(d.X)
        assert (d.frame_view["season"].to_numpy() == d.seasons.to_numpy()).all()


# --------------------------------------------------------------------------
# the implied-price model -- METHODOLOGY §17.1
# --------------------------------------------------------------------------

class TestImpliedPriceModelCannotSeeAPrice:
    def test_no_monetary_column_reaches_the_implied_price_model(self) -> None:
        """A residual whose model saw the price would predict the price from the
        price, and the residual would be noise rather than a signal."""
        frame = _frame()
        d = design.build(frame, "target_log_comp_t2", goalkeepers="exclude")
        numeric, categorical = oos.implied_price_columns(cfg, d)
        monetary = set(diagnostics.FEATURE_GROUPS["monetary"])
        assert not (set(numeric) | set(categorical)) & monetary

    def test_no_transfermarkt_presence_column_reaches_it_either(self) -> None:
        """Whether Transfermarkt tracks a player is a fact about a data source,
        not about the player, and §4.6 showed the classifier leaning on it."""
        frame = _frame()
        d = design.build(frame, "target_log_comp_t2", goalkeepers="exclude")
        numeric, categorical = oos.implied_price_columns(cfg, d)
        presence = set(diagnostics.FEATURE_GROUPS["transfermarkt_presence"])
        assert not (set(numeric) | set(categorical)) & presence

    def test_the_excluded_groups_come_from_config_not_from_code(self) -> None:
        groups = cfg.require("evaluation", "signal", "implied_price_excluded_groups")
        assert set(groups) == {"monetary", "transfermarkt_presence"}
        assert all(g in diagnostics.FEATURE_GROUPS for g in groups), (
            "a group named in config that does not exist would silently exclude "
            "nothing")


class TestLogTransform:
    def test_a_negative_price_becomes_missing_rather_than_an_error(self) -> None:
        out = oos.log1p_of(pd.Series([100.0, -1.0, 0.0]))
        assert np.isfinite(out[0]) and np.isnan(out[1]) and out[2] == 0.0

    def test_it_matches_the_transform_the_targets_use(self) -> None:
        """A residual and its target on different scales is a subtraction that
        produces a number and means nothing."""
        assert oos.log1p_of(pd.Series([500_000.0]))[0] == pytest.approx(
            np.log1p(500_000.0))


# --------------------------------------------------------------------------
# the built panel
# --------------------------------------------------------------------------

@requires_panel
class TestBuiltPanel:
    @staticmethod
    def _panel() -> pd.DataFrame:
        return pd.read_parquet(PANEL)

    def test_every_row_is_from_a_scored_test_season(self) -> None:
        panel = self._panel()
        assert set(panel["season"].unique()) == {2019, 2020, 2021, 2022, 2023}

    def test_the_panel_is_wider_than_the_labelled_population(self) -> None:
        """If these were equal the backtest would be ranking only the players
        whose outcome was recorded."""
        panel = self._panel()
        assert panel["target_log_mv_t2"].isna().sum() > 0
        assert panel["target_log_mv_t2"].notna().mean() < 0.75

    def test_the_residual_is_the_observed_price_minus_the_implied_one(self) -> None:
        panel = self._panel()
        ok = panel["comp_residual"].notna()
        expected = (oos.log1p_of(panel.loc[ok, "guaranteed_compensation"])
                    - panel.loc[ok, "implied_log_comp"].to_numpy())
        assert np.allclose(panel.loc[ok, "comp_residual"], expected)

    def test_the_track_1_margin_is_the_model_minus_the_fitted_bar(self) -> None:
        panel = self._panel()
        assert np.allclose(panel["comp_model_margin"],
                           panel["pred_log_comp_t2"] - panel["naive_log_comp_t2"])

    def test_one_row_per_player_season(self) -> None:
        panel = self._panel()
        assert not panel.duplicated(["player_id", "season"]).any()

    def test_no_goalkeeper_is_scored(self) -> None:
        frame = pd.read_parquet(cfg.path("processed") / "model_frame.parquet")
        keepers = set(frame.loc[frame["is_goalkeeper"].astype(bool), "player_id"])
        panel = self._panel()
        overlap = set(panel["player_id"]) & keepers
        assert not overlap, f"{len(overlap)} goalkeepers scored on an outfield scale"

    def test_market_value_components_are_not_available_for_everyone(self) -> None:
        """A structural limitation rather than a bug, and one the score has to
        state: the market-value half of the signal exists only for the
        Transfermarkt-matched subpopulation, which is not a random subset."""
        panel = self._panel()
        coverage = panel.groupby("season")["mv_residual"].apply(lambda s: s.notna().mean())
        assert coverage.min() < 0.75
        assert coverage.is_monotonic_increasing, (
            "coverage rising across the backtest seasons is the §17.4 hazard "
            "and must stay visible")
