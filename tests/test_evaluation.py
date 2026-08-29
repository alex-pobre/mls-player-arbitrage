"""Tests for the Phase 6 evaluation layer.

The expensive mistakes here are not wrong metrics — a wrong hit rate is visible
— but wrong *populations*. A backtest that ranks only the players whose outcome
was later recorded, or a residual fitted on a season it then scores, produces a
number that looks like skill and is an artefact. Each of those has a test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (backtest, coverage, growth_target, oos,
                            opportunity, power, robustness, signals,
                            undervaluation)
from src.models import design, diagnostics, validation
from src.utils.config import load_config

cfg = load_config()
ROOT = Path(__file__).resolve().parents[1]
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

    def test_the_scored_folds_are_exactly_the_ones_phase_5_reported(self) -> None:
        """The panel extends earlier than the scored folds on purpose -- those
        rows carry signals for the nested comparison to fit on and are never
        scored. If `scored_fold` ever drifted from Phase 5's folds, Phase 6
        would be reporting metrics on a different history."""
        panel = self._panel()
        scored = set(panel.loc[panel["scored_fold"].astype(bool), "season"])
        assert scored == {2019, 2020, 2021, 2022, 2023}

    def test_the_signal_only_seasons_exist_and_are_excluded_from_scoring(self) -> None:
        panel = self._panel()
        unscored = panel[~panel["scored_fold"].astype(bool)]
        assert len(unscored) > 0
        assert unscored["season"].max() < 2019
        assert unscored["comp_residual"].notna().any(), (
            "these rows exist to carry a signal; without one they are dead weight")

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


# --------------------------------------------------------------------------
# the undervaluation signal -- METHODOLOGY §17.1 and §17.2
# --------------------------------------------------------------------------

class TestNestedComparison:
    def test_the_baseline_already_knows_the_price(self) -> None:
        """The gate question is 'beyond pick cheap players'. A comparison whose
        baseline did not contain the price would answer a different one."""
        assert set(undervaluation.PRICE_COLUMNS) == {"log_comp_now", "log_mv_now"}

    def test_a_missing_price_gets_an_indicator_rather_than_a_silent_median(self) -> None:
        """A market value is absent for 19-41% of the population and §10.3
        established that absence is informative. Imputing and saying nothing
        would weaken the opponent this test is meant to be strong."""
        rows = pd.DataFrame({"log_comp_now": [1.0, 2.0, np.nan],
                             "log_mv_now": [3.0, np.nan, 5.0]})
        X, _ = undervaluation._matrix(rows, None, None)
        assert "log_mv_now__missing" in X.columns
        assert X["log_mv_now__missing"].tolist() == [0.0, 1.0, 0.0]
        assert X["log_mv_now"].notna().all(), "the level is filled, the fact is kept"

    def test_the_test_folds_median_never_fills_the_test_fold(self) -> None:
        """The training fold's median is passed forward explicitly. Recomputing
        it on the test rows would let a fold's own distribution decide how its
        gaps are filled."""
        train = pd.DataFrame({"log_comp_now": [1.0, 1.0, 1.0],
                              "log_mv_now": [2.0, 2.0, 2.0]})
        test = pd.DataFrame({"log_comp_now": [np.nan], "log_mv_now": [99.0]})
        _, medians = undervaluation._matrix(train, None, None)
        X_test, _ = undervaluation._matrix(test, None, medians)
        assert X_test["log_comp_now"].iloc[0] == 1.0, (
            "filled from training, not from the test fold's own single row")


class TestVerdictThresholdsComeFromPreRegistration:
    def _result(self, mean, positive, scored=5):
        return {"mean_increment": mean, "folds_positive": positive,
                "folds_scored": scored, "metric": "r2"}

    def test_a_negative_increment_fails_however_many_folds_are_positive(self) -> None:
        v = undervaluation.apply_thresholds(cfg, self._result(-0.01, 4))
        assert v["verdict"] == "FAIL"

    def test_a_positive_increment_in_too_few_folds_is_weak_not_pass(self) -> None:
        """§17.1: an unstable increment is not a signal."""
        v = undervaluation.apply_thresholds(cfg, self._result(0.05, 3))
        assert v["verdict"] == "WEAK"

    def test_a_positive_increment_in_almost_every_fold_passes(self) -> None:
        v = undervaluation.apply_thresholds(cfg, self._result(0.05, 5))
        assert v["verdict"] == "PASS" and v["material"]

    def test_a_pass_below_the_materiality_threshold_is_labelled_immaterial(self) -> None:
        """§17.1 forbids describing an immaterial increment as a finding."""
        v = undervaluation.apply_thresholds(cfg, self._result(0.001, 5))
        assert v["verdict"] == "PASS" and not v["material"]
        assert "forbids" in v["immaterial_note"]

    def test_the_thresholds_are_read_from_config_not_hard_coded(self) -> None:
        v = undervaluation.apply_thresholds(cfg, self._result(0.05, 5))
        assert v["materiality_threshold"] == cfg.require(
            "evaluation", "signal", "materiality")


class TestTrackOneConsequence:
    """§17.2's consequence was fixed before the result existed, so the code that
    applies it must not be able to soften it."""

    def _comparison(self, signal, verdict, material=True):
        return {"signal": signal, "outcome": "mv_growth_t2", "verdict": verdict,
                "material": material, "pre_registered": True,
                "family": "linear", "baseline": "price"}

    def test_no_track_1_signal_passing_makes_track_1_a_control(self) -> None:
        v = undervaluation.track_1_verdict([
            self._comparison("comp_residual", "FAIL"),
            self._comparison("comp_model_margin", "WEAK")])
        assert v["track_1_is_a_control"] is True
        assert "CONTROL" in v["consequence"]

    def test_one_passing_signal_is_enough_to_avoid_the_control_framing(self) -> None:
        v = undervaluation.track_1_verdict([
            self._comparison("comp_residual", "FAIL"),
            self._comparison("comp_model_margin", "PASS")])
        assert v["track_1_is_a_control"] is False

    def test_the_post_hoc_age_baseline_cannot_satisfy_17_2(self) -> None:
        """The age-controlled comparison was added after seeing the result. It
        is a diagnostic, and a diagnostic must not be able to decide a
        pre-registered verdict."""
        diagnostic = {**self._comparison("comp_residual", "PASS"),
                      "baseline": "price_and_age", "pre_registered": False}
        v = undervaluation.track_1_verdict([
            diagnostic, self._comparison("comp_model_margin", "FAIL")])
        assert v["track_1_is_a_control"] is True, (
            "a post-hoc baseline decided a pre-registered verdict")

    def test_a_track_2_signal_cannot_satisfy_a_track_1_condition(self) -> None:
        v = undervaluation.track_1_verdict([
            self._comparison("mv_residual", "PASS"),
            self._comparison("comp_residual", "FAIL"),
            self._comparison("comp_model_margin", "FAIL")])
        assert v["track_1_is_a_control"] is True


# --------------------------------------------------------------------------
# the backtest -- brief §29
# --------------------------------------------------------------------------

def _candidates(n=100, season=2020) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame({
        "player_id": [f"p{i}" for i in range(n)],
        "season": season,
        "guaranteed_compensation": rng.lognormal(12, 0.8, n),
        "market_value_eur": rng.lognormal(13, 1.0, n),
        "obs_log_mv_growth": rng.normal(0.2, 0.8, n),
        "target_log_mv_t2": rng.normal(13.5, 1.0, n),
        "target_mv_doubled_t2": rng.random(n) > 0.6,
        "target_any_fee_transfer_t2": rng.random(n) > 0.8,
        "target_max_transfer_fee_eur_t2": rng.lognormal(13, 1, n),
        "age_at_league_year_end": rng.integers(18, 35, n).astype(float),
        "ga_total_p90": rng.normal(0, 0.2, n),
        "goals_p90": rng.random(n) * 0.6,
        "pred_log_mv_growth": rng.normal(0, 0.5, n),
        "pred_log_mv_t2": rng.normal(13.5, 1.0, n),
        "score_sale_t2": rng.random(n),
        "comp_residual": rng.normal(0, 0.7, n),
        "mv_residual": rng.normal(0, 0.7, n),
        "comp_model_margin": rng.normal(0, 0.3, n),
        # The fifth Opportunity Score component. Absent until the refusal tests
        # were written, which meant the fixture could not represent a fully
        # scoreable population -- the same shape as the bug being tested for.
        "mv_interval_half_90": rng.uniform(0.5, 2.5, n),
        "pred_log_comp_growth": rng.normal(0.2, 0.4, n),
        "scored_fold": True,
    })


class TestSelection:
    def test_a_row_whose_ranking_column_is_missing_is_not_a_candidate(self) -> None:
        """Letting it in at the bottom would pad a thin strategy with arbitrary
        players and pull it toward the population mean."""
        rows = _candidates(50)
        rows.loc[rows.index[:45], "pred_log_mv_growth"] = np.nan
        picked = backtest.select(rows, "model_predicted_mv_growth", 20, 1)
        assert len(picked) == 5

    def test_the_cheapest_strategy_really_picks_the_cheapest(self) -> None:
        rows = _candidates(50)
        picked = backtest.select(rows, "cheapest", 10, 1)
        cutoff = rows["guaranteed_compensation"].nsmallest(10).max()
        assert picked["guaranteed_compensation"].max() <= cutoff

    def test_the_budget_skips_an_unaffordable_player_rather_than_stopping(self) -> None:
        """A club that cannot afford its first choice signs its second; it does
        not stop recruiting."""
        rows = _candidates(50)
        rows.loc[rows.index[0], "guaranteed_compensation"] = 1e12
        rows.loc[rows.index[0], "pred_log_mv_growth"] = 1e6
        picked = backtest.select(rows, "model_predicted_mv_growth", 10, 1,
                                 budget=float(rows["guaranteed_compensation"]
                                              .nsmallest(20).sum()))
        assert rows.index[0] not in picked.index
        assert len(picked) > 1

    def test_a_strategy_whose_column_is_absent_reports_that_it_did_not_run(self) -> None:
        """Three of brief §29's baselines silently reported zeros on the first
        run because the panel was not carrying their performance columns. Zero
        growth and no growth read identically in a table."""
        rows = _candidates(60).drop(columns=["goals_p90"])
        result = backtest.run_strategy(cfg, rows, "highest_goals_p90", 20, 1, False)
        assert result["ran"] is False
        assert "absent" in result["pooled"]["error"]


class TestPortfolioScoring:
    def test_the_scoreable_share_is_reported_with_the_outcome(self) -> None:
        """§17.4. A strategy that selects well-tracked players is measured on a
        different population, and in separate tables that reads as skill."""
        rows = _candidates(60)
        rows.loc[rows.index[:30], "obs_log_mv_growth"] = np.nan
        scored = backtest.score_portfolio(rows.head(40), rows)
        assert scored["scoreable_growth"] < 1.0
        assert "population_scoreable_growth" in scored

    def test_downside_and_concentration_are_reported_not_just_the_median(self) -> None:
        """One Almada and nineteen zeros is not a strategy."""
        rows = _candidates(60)
        scored = backtest.score_portfolio(rows.head(20), rows)
        assert "share_that_fell" in scored and "p10_log_mv_growth" in scored
        assert "top_contributor_share" in scored

    def test_the_currency_figure_is_named_simulated(self) -> None:
        """Brief §29 forbids an ROI claim without observable acquisition costs,
        and this project does not observe them."""
        scored = backtest.score_portfolio(_candidates(60).head(20), _candidates(60))
        assert "simulated_value_creation_eur" in scored
        assert not any("roi" in k or "return" in k for k in scored)


# --------------------------------------------------------------------------
# the Opportunity Score -- brief §30, METHODOLOGY §17.3
# --------------------------------------------------------------------------

class TestOpportunityScoreIsAnOrdering:
    def test_every_component_carries_a_provenance_label(self) -> None:
        """Brief §30 requires observed / estimated / predicted / simulated /
        assumed on every component, wherever the score is displayed."""
        allowed = {"observed", "estimated", "predicted", "simulated", "assumed"}
        for row in opportunity.component_manifest(cfg):
            assert row["provenance"] in allowed, row

    def test_the_manifest_is_generated_from_the_definitions_it_describes(self) -> None:
        """Transcribing it by hand is how a component gets added to the score
        and left out of its own labelling."""
        assert ({r["component"] for r in opportunity.component_manifest(cfg)}
                == set(opportunity.COMPONENTS))

    def test_the_classifier_enters_only_as_a_rank(self) -> None:
        """§17.3. Its Brier skill is +0.041; the number is not a probability."""
        spec = opportunity.COMPONENTS["sale_likelihood_rank"]
        assert "RANK ONLY" in spec["note"]
        rows = _candidates(80)
        ranks = opportunity.component_ranks(rows)
        assert ranks["sale_likelihood_rank"].between(0, 1).all()

    def test_the_score_is_bounded_and_therefore_not_a_currency(self) -> None:
        rows = _candidates(80)
        weights = dict(cfg.require("evaluation", "opportunity_score", "weights"))
        values = opportunity.score(rows, weights).dropna()
        assert values.between(0, 1).all()

    def test_ranks_are_computed_within_season(self) -> None:
        """Pooling seasons would let league-wide compensation inflation make
        later seasons score higher for no reason."""
        early, late = _candidates(60, 2019), _candidates(60, 2023)
        late["guaranteed_compensation"] *= 3
        both = pd.concat([early, late], ignore_index=True)
        scored = opportunity.add_scores(cfg, both)
        by_season = scored.groupby("season")["opportunity_score"].mean()
        assert abs(by_season.loc[2019] - by_season.loc[2023]) < 0.10

    def test_a_player_missing_a_component_is_unscoreable_not_reweighted(self) -> None:
        """Reweighting around a gap would score two players on two different
        scales and put them in one ranking."""
        rows = _candidates(80)
        rows.loc[rows.index[:20], "mv_residual"] = np.nan
        weights = dict(cfg.require("evaluation", "opportunity_score", "weights"))
        values = opportunity.score(rows, weights)
        assert values.iloc[:20].isna().all()
        assert values.iloc[20:].notna().all()

    def test_the_briefs_own_formula_is_built_so_it_can_be_measured(self) -> None:
        """Brief §30 says do not adopt it automatically. Rejecting it without
        scoring it would be a preference rather than a finding."""
        values = opportunity.brief_expected_surplus(_candidates(50))
        assert values.notna().any()
        assert "brief_expected_surplus" in backtest.SCORE_STRATEGIES


class TestFormulationsAreNamedForWhatTheyNeed:
    """A formulation called "ASA-only" turned out to need the Transfermarkt
    overlay: its sale-likelihood component is built from transfer records, not
    from valuations, so avoiding the valuation columns was not enough. It ran
    fine on the primary tier and did not exist on the tier it was named for.

    These pin the naming to the declared dependencies, so the next formulation
    cannot repeat it."""

    def test_every_component_declares_both_dependencies(self) -> None:
        for name, spec in opportunity.COMPONENTS.items():
            assert "needs_market_value" in spec, name
            assert "needs_transfermarkt" in spec, name

    def test_a_component_needing_a_market_value_needs_the_overlay(self) -> None:
        """The overlay is where market values come from. The reverse does not
        hold, and that asymmetry is the whole point of two fields."""
        for name, spec in opportunity.COMPONENTS.items():
            if spec["needs_market_value"]:
                assert spec["needs_transfermarkt"], name

    def test_the_asa_only_formulation_needs_no_overlay_at_all(self) -> None:
        for name in opportunity.ASA_ONLY_COMPONENTS:
            assert not opportunity.COMPONENTS[name]["needs_transfermarkt"], (
                f"`{name}` needs the overlay, so a formulation containing it "
                f"cannot be called ASA-only")

    def test_the_no_valuation_formulation_needs_no_market_value(self) -> None:
        for name in opportunity.NO_VALUATION_COMPONENTS:
            assert not opportunity.COMPONENTS[name]["needs_market_value"], name

    def test_the_two_formulations_are_actually_different(self) -> None:
        """If they were the same set, one of the two names would be wrong."""
        assert (set(opportunity.ASA_ONLY_COMPONENTS)
                != set(opportunity.NO_VALUATION_COMPONENTS))

    def test_both_are_backtested_rather_than_only_published(self) -> None:
        for name in ("opportunity_score_asa_only", "opportunity_score_no_valuation"):
            assert name in backtest.SCORE_STRATEGIES


# --------------------------------------------------------------------------
# robustness -- brief §34, §48, METHODOLOGY §17.5
# --------------------------------------------------------------------------

class TestStabilityVerdict:
    def _results(self, weighting, noise):
        return {"weighting": {"comparisons": [{"mean_overlap": v} for v in weighting]},
                "seed": {"comparisons": [{"mean_overlap": v} for v in noise]}}

    def test_a_low_overlap_forces_the_specification_sensitive_label(self) -> None:
        v = robustness.verdict(cfg, self._results([0.2, 0.3], [0.3, 0.4]))
        assert v["state"] == "SPECIFICATION-SENSITIVE"
        assert "NOT presented as recommendations" in v["consequence"]

    def test_a_high_overlap_is_reported_stable(self) -> None:
        v = robustness.verdict(cfg, self._results([0.9, 0.95], [0.9, 0.92]))
        assert v["state"] == "STABLE" and v["is_stable"] is True

    def test_the_mean_never_hides_a_family_that_fails(self) -> None:
        """0.41 averaged with 0.94 is 0.61, which reads as qualified and is two
        different answers. The per-family split is reported beside it."""
        v = robustness.verdict(cfg, self._results([0.41], [0.94]))
        assert v["by_family"]["weighting"]["state"] == "SPECIFICATION-SENSITIVE"
        assert v["by_family"]["input_noise"]["state"] == "STABLE"
        assert v["weakest_family"] == "weighting"
        assert "SPECIFICATION-SENSITIVE" in v["split_note"]

    def test_the_thresholds_are_the_pre_registered_ones(self) -> None:
        v = robustness.verdict(cfg, self._results([0.6], [0.6]))
        assert v["thresholds"]["unstable_below"] == cfg.require(
            "evaluation", "robustness", "overlap_unstable_below")


class TestBreakoutThresholdMatchesThePhase4Label:
    """Two definitions of one quantity in one document is a defect even when
    both are defensible.

    The first version of the sensitivity table compared log1p differences
    against log(multiple) and disagreed with `target_mv_doubled_t2` on 49 of
    1,434 rows -- every one a player whose value doubled EXACTLY, because
    log1p(2v+1) - log1p(v+1) falls ~1e-7 short of log(2) and Transfermarkt
    publishes round numbers. It shifted the population rate from 0.190 to 0.156.
    """

    @pytest.mark.skipif(not PANEL.exists(), reason="panel not built")
    def test_the_sensitivity_table_reproduces_the_label_at_the_phase_4_multiple(self) -> None:
        panel = pd.read_parquet(cfg.path("processed") / "opportunity_scores.parquet")
        panel = panel[panel["scored_fold"].astype(bool)]
        out = robustness.breakout_threshold_sensitivity(cfg, panel, 20)

        multiple = float(cfg.require("targets", "breakout_multiple"))
        row = next(r for r in out["by_multiple"] if r["multiple"] == multiple)

        label = panel["target_mv_doubled_t2"]
        expected = float(label.dropna().astype(bool).mean())
        assert row["population_rate"] == pytest.approx(expected, abs=0.005), (
            "the derived breakout rate and the Phase 4 label disagree")

    def test_an_exact_doubling_counts_as_a_breakout(self) -> None:
        """The boundary case that was being dropped."""
        rows = _candidates(60)
        rows["market_value_eur"] = 1_000_000.0
        rows["target_log_mv_t2"] = np.log1p(2_000_000.0)
        rows["opportunity_score"] = np.linspace(0, 1, len(rows))
        out = robustness.breakout_threshold_sensitivity(cfg, rows, 20)
        row = next(r for r in out["by_multiple"] if r["multiple"] == 2.0)
        assert row["population_rate"] == 1.0


class TestOverlap:
    def test_identical_shortlists_overlap_completely(self) -> None:
        assert robustness.overlap({1, 2, 3}, {1, 2, 3}) == 1.0

    def test_disjoint_shortlists_overlap_not_at_all(self) -> None:
        assert robustness.overlap({1, 2}, {3, 4}) == 0.0

    def test_an_empty_shortlist_is_not_scored_as_agreement(self) -> None:
        assert np.isnan(robustness.overlap(set(), {1, 2}))


class TestProspectiveWeighting:
    def test_the_first_season_is_skipped_because_it_has_no_history(self) -> None:
        """Choosing a formulation using the season you then score it on is
        picking the specification off the test set."""
        panel = pd.concat([_candidates(120, s) for s in (2019, 2020, 2021)],
                          ignore_index=True)
        scored = opportunity.add_scores(cfg, panel)
        out = robustness.prospective_weighting(cfg, scored, 20)
        assert out["by_season"][0]["chosen_from_history"] is None
        assert out["folds_scored"] < len(out["by_season"])

    def test_hindsight_is_reported_as_the_bound_nobody_could_reach(self) -> None:
        panel = pd.concat([_candidates(120, s) for s in (2019, 2020, 2021)],
                          ignore_index=True)
        out = robustness.prospective_weighting(
            cfg, opportunity.add_scores(cfg, panel), 20)
        assert out["best_in_hindsight_mean"] >= (out["prospective_mean"] or -9)


# --------------------------------------------------------------------------
# the rendered report
# --------------------------------------------------------------------------

@pytest.mark.skipif(not (cfg.path("reports") / "backtest.json").exists(),
                    reason="Phase 6 results not built")
class TestRenderedReport:
    @staticmethod
    def _text() -> str:
        return (cfg.path("reports") / "business_evaluation.md").read_text(encoding="utf-8")

    def test_the_report_exists_and_answers_the_gate_question(self) -> None:
        text = self._text()
        assert "pick cheap players" in text
        assert "did not run" not in text or "_did not run" in text

    def test_every_backtest_row_carries_its_scoreable_share(self) -> None:
        """§17.4 in the rendered artefact, not only in the JSON."""
        assert "**Scoreable**" in self._text()

    def test_no_currency_figure_is_called_a_return(self) -> None:
        """Brief §29 forbids an ROI claim without observable acquisition costs.

        Checked as a claim rather than as a string: the words appear in this
        report precisely because it disclaims them, so an absence rule would
        fail on its own disclaimer. Every line mentioning a return must be
        negating one.
        """
        text = self._text().lower()
        assert "simulated value creation" in text, (
            "brief §29 requires the currency figure to carry that name")

        negations = ("no ", "not ", "forbid", "prohibit", "without", "never")
        offenders = [
            line for line in text.splitlines()
            if ("roi" in line.split() or "return on investment" in line
                or "return" in line)
            and not any(n in line for n in negations)]
        assert offenders == [], (
            f"a figure is presented as a return: {offenders[:2]}")


# --------------------------------------------------------------------------
# Phase 6b -- post-hoc exploration, METHODOLOGY §19
# --------------------------------------------------------------------------

class TestPostHocSignalsCannotDecideAPreRegisteredVerdict:
    """§19's first sentence, enforced in code rather than in prose.

    A post-hoc signal that could satisfy §17.2 would make the pre-registration
    decorative — the search would simply keep going until something passed."""

    def test_every_6b_signal_is_marked_post_hoc(self) -> None:
        for name in ("trajectory_signal", "playing_time_growth",
                     "age_curve_deviation"):
            spec = undervaluation.SIGNALS[name]
            assert spec["phase"] == "6b"
            assert spec["pre_registered"] is False

    def test_a_6b_signal_passing_cannot_make_track_1_a_product(self) -> None:
        passing_6b = {"signal": "age_curve_deviation", "outcome": "mv_growth_t2",
                      "verdict": "PASS", "material": True, "pre_registered": True,
                      "family": "linear", "baseline": "price"}
        failing_6 = {"signal": "comp_residual", "outcome": "mv_growth_t2",
                     "verdict": "FAIL", "material": False, "pre_registered": True,
                     "family": "linear", "baseline": "price"}
        v = undervaluation.track_1_verdict([passing_6b, failing_6])
        assert v["track_1_is_a_control"] is True, (
            "a post-hoc signal decided a pre-registered verdict")
        assert "age_curve_deviation" not in str(v["signals_tested"])

    def test_the_6b_signals_reuse_the_17_1_thresholds(self) -> None:
        """§19.4: a post-hoc search that got its own bar would be choosing the
        bar after seeing the game."""
        assert cfg.get("evaluation", "exploration", "signal") is None
        assert cfg.require("evaluation", "signal", "min_positive_folds") == 4


class TestAgeCurveIsFittedOnTrainingSeasonsOnly:
    def _rows(self, season, level, n=500):
        """Deliberately above the 150-row-per-position floor: five positions at
        100 rows each per season, so two training seasons clear it."""
        rng = np.random.default_rng(int(season))
        return pd.DataFrame({
            "season": season,
            "general_position": ["CB", "FB", "CM", "W", "ST"] * (n // 5),
            "age_at_league_year_end": rng.uniform(18, 34, n),
            "ga_total_p90": level + rng.normal(0, 0.01, n),
        })

    def test_a_test_season_shift_does_not_move_the_curve(self) -> None:
        """The curve must come from the training seasons. If the test season's
        own level fed back into it, every deviation would be near zero by
        construction and the signal would measure nothing."""
        train = pd.concat([self._rows(s, 0.0) for s in (2017, 2018)],
                          ignore_index=True)
        predict = self._rows(2019, 5.0)
        deviation = signals.age_curve_deviation(cfg, train, predict)
        assert deviation.dropna().mean() > 4.0, (
            "the shifted test season should sit far above a curve fitted "
            "without it")

    def test_a_position_below_the_row_floor_gets_no_curve(self) -> None:
        """A curve through nine points is a hope, not a curve. The thin position
        gets a null; the others must still be scored, or the test would pass by
        the module simply doing nothing."""
        full = pd.concat([self._rows(s, 0.0) for s in (2017, 2018)],
                         ignore_index=True)
        train = pd.concat([full[full["general_position"] != "ST"],
                           full[full["general_position"] == "ST"].head(9)],
                          ignore_index=True)
        predict = self._rows(2019, 0.0)
        deviation = signals.age_curve_deviation(cfg, train, predict)

        thin = predict["general_position"] == "ST"
        assert deviation[thin].isna().all()
        assert deviation[~thin].notna().all(), (
            "the well-populated positions should still get a curve")


class TestRankComposites:
    def test_a_row_missing_any_component_is_left_null(self) -> None:
        """Averaging over a varying number of components would put two players
        on two different scales in one ranking."""
        rows = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0],
                             "b": [1.0, np.nan, 3.0, 4.0]})
        out = signals._rank_composite(rows, ["a", "b"])
        assert out.notna().tolist() == [True, False, False, True]

    def test_it_is_a_rank_and_therefore_bounded(self) -> None:
        rng = np.random.default_rng(1)
        rows = pd.DataFrame({"a": rng.lognormal(0, 3, 200),
                             "b": rng.normal(0, 1, 200)})
        out = signals._rank_composite(rows, ["a", "b"]).dropna()
        assert out.between(0, 1).all(), (
            "a z-score composite of these two would be the lognormal column "
            "with decoration")

    def test_the_composites_exclude_minutes_from_the_production_signal(self) -> None:
        """Letting minutes into both would make trajectory and playing-time
        growth partly the same signal, and their agreement would look like
        corroboration."""
        spec = cfg.require("evaluation", "exploration", "signals")
        production = set(spec["trajectory"]["components"])
        minutes = set(spec["playing_time_growth"]["components"])
        assert not production & minutes


class TestGrowthTargets:
    def _design_and_fold(self):
        frame = _frame(seasons=range(2015, 2024), per_season=60)
        d = design.build(frame, "target_log_comp_t2", goalkeepers="exclude")
        folds = validation.rolling_origin(d.seasons.tolist())
        return d, folds[-1]

    def test_growth_is_the_level_minus_the_current_salary(self) -> None:
        d, fold = self._design_and_fold()
        built = growth_target.build_targets(cfg, d, fold)
        current = growth_target._log1p(d.frame_view["guaranteed_compensation"])
        assert np.allclose(built["growth"], built["level"] - current, equal_nan=True)

    def test_the_residual_slope_is_fitted_without_the_test_fold(self) -> None:
        """Fitting it on everything would use the answer. The check: corrupting
        the test season must not change the slope."""
        d, fold = self._design_and_fold()
        clean = growth_target.build_targets(cfg, d, fold)["_fitted_slope"]

        corrupted = design.Design(**{**d.__dict__})
        y = d.y.copy()
        y[d.seasons == fold.test_season] += 50.0
        corrupted.y = y
        moved = growth_target.build_targets(cfg, corrupted, fold)["_fitted_slope"]
        assert clean == pytest.approx(moved), (
            "the test fold moved a slope that should have been fitted without it")

    def test_cohort_medians_come_from_the_training_seasons_only(self) -> None:
        d, fold = self._design_and_fold()
        clean = growth_target.build_targets(cfg, d, fold)["cohort_growth"]

        corrupted = design.Design(**{**d.__dict__})
        y = d.y.copy()
        test = (d.seasons == fold.test_season).to_numpy()
        y[test] += 50.0
        corrupted.y = y
        moved = growth_target.build_targets(cfg, corrupted, fold)["cohort_growth"]
        # The test rows' own values shift by 50; the medians subtracted from
        # them must not, so the difference is exactly 50 everywhere.
        delta = (moved - clean)[test]
        assert np.allclose(delta[np.isfinite(delta)], 50.0), (
            "a test-season shift moved the cohort medians, so the target saw "
            "its own answer")

    def test_all_four_specifications_are_evaluated(self) -> None:
        """§19.4: anything tried appears in the write-up."""
        assert set(cfg.require("evaluation", "exploration", "targets")) == {
            "level", "growth", "growth_residual", "cohort_growth"}


@pytest.mark.skipif(not (cfg.path("reports") / "growth_target.json").exists(),
                    reason="growth-target results not built")
class TestGrowthTargetResults:
    @staticmethod
    def _result() -> dict:
        import json
        return json.loads((cfg.path("reports") / "growth_target.json")
                          .read_text(encoding="utf-8"))

    def test_the_recorded_expectation_travels_with_the_result(self) -> None:
        """§19.2 exists so a lower R² cannot be read as failure afterwards. If
        the expectation is not in the document, it cannot do that job."""
        result = self._result()
        assert result["post_hoc"] is True
        assert "LOWER R²" in result["expectation_recorded_in_advance"]

    def test_the_naive_baseline_collapses_on_a_de_persisted_target(self) -> None:
        """The mechanism behind Part C. If this ever stops holding, the
        level/growth comparison no longer demonstrates what it claims."""
        by_target = self._result()["by_target"]
        assert by_target["level"]["naive_baseline_r2"] > 0.5
        assert by_target["growth_residual"]["naive_baseline_r2"] < 0.05

    def test_every_specification_that_was_run_is_reported(self) -> None:
        result = self._result()
        assert set(result["by_target"]) == set(
            cfg.require("evaluation", "exploration", "targets"))


# --------------------------------------------------------------------------
# Phase 6c -- detection floor and coverage gap, METHODOLOGY §21
# --------------------------------------------------------------------------

class TestDetectionFloor:
    def test_a_larger_spread_needs_a_larger_effect_to_detect(self) -> None:
        tight = power.paired_mde(np.array([0.1, 0.11, 0.09, 0.10, 0.10]))
        loose = power.paired_mde(np.array([0.1, 0.9, -0.7, 0.4, -0.2]))
        assert loose["mde"] > tight["mde"]

    def test_more_pairs_lower_the_floor(self) -> None:
        rng = np.random.default_rng(4)
        values = rng.normal(0, 0.3, 40)
        few = power.paired_mde(values[:5])
        many = power.paired_mde(values)
        assert many["mde"] < few["mde"]

    def test_too_few_pairs_yields_no_floor_rather_than_a_confident_one(self) -> None:
        """Two folds cannot support a floor. Returning one anyway is how a thin
        stratum comes to look like a strong result."""
        out = power.paired_mde(np.array([0.05, 0.07]))
        assert out["usable"] is False
        assert out["n"] == 2

    def test_the_floor_carries_its_own_interval(self) -> None:
        """The sd is estimated on n-1 degrees of freedom, so at n=5 the floor is
        itself very uncertain. A point estimate would hide that."""
        out = power.paired_mde(np.array([0.1, -0.3, 0.2, 0.0, 0.4]))
        low, high = out["mde_ci"]
        assert low < out["mde"] < high
        assert high / low > 2, "at five pairs the interval should be wide"

    def test_the_assumptions_travel_with_the_number(self) -> None:
        out = power.paired_mde(np.array([0.1, -0.3, 0.2, 0.0, 0.4]))
        assert out["alpha"] == 0.05 and out["power"] == 0.80
        assert "sd_of_differences" in out and "t_multiplier" in out

    def test_the_player_level_bound_is_labelled_optimistic(self) -> None:
        """It assumes independent players, and they are not."""
        out = power.two_sample_mde(0.88, 100)
        assert "OPTIMISTIC" in out["caveat"]

    def test_reader_units_convert_log_points_to_a_value_difference(self) -> None:
        out = power.in_reader_units(np.log(2.0), 1_000_000.0, 20)
        assert out["end_value_multiple"] == pytest.approx(2.0, abs=1e-3)
        assert out["end_value_pct_difference"] == pytest.approx(100.0, abs=0.1)
        assert out["illustrative_portfolio_difference_eur"] == pytest.approx(
            20_000_000.0, rel=1e-3)

    def test_the_value_figure_is_not_presented_as_a_return(self) -> None:
        out = power.in_reader_units(0.5, 500_000.0, 20)
        assert "illustration" in out["caveat"] and "not a valuation" in out["caveat"]

    def test_a_high_floor_is_reported_as_a_limitation_not_a_pass(self) -> None:
        """The verdict must say what a high floor means. Reporting the number
        without it would let a reader take the null as conclusive."""
        ordering = {"comparisons": [{
            "treatment": "model_predicted_mv_growth", "control": "cheapest",
            "paired": power.paired_mde(np.array([-0.3, 0.3, -0.2, 0.0, 0.5])),
            "mde_in_reader_units": power.in_reader_units(0.5, 675_000.0, 20)}]}
        h = power.headline(ordering)
        assert h["usable"] and "cannot rule out a useful one" in h["verdict"]


@pytest.mark.skipif(not (cfg.path("reports") / "detection_floor.json").exists(),
                    reason="detection floor not computed")
class TestDetectionFloorResults:
    @staticmethod
    def _result() -> dict:
        import json
        return json.loads((cfg.path("reports") / "detection_floor.json")
                          .read_text(encoding="utf-8"))

    def test_it_is_labelled_post_hoc(self) -> None:
        assert self._result()["post_hoc"] is True

    def test_the_design_detects_the_large_effects_it_should(self) -> None:
        """A floor calculation that showed the design detecting nothing would be
        evidence the calculation was wrong, not that the design was useless."""
        comparisons = self._result()["ordering_arm"]["comparisons"]
        versus_random = next(c for c in comparisons if c["control"] == "random")
        assert versus_random["paired"]["observed_p_two_sided"] < 0.05

    def test_the_headline_sentence_states_its_power_level(self) -> None:
        sentence = self._result()["headline"]["sentence"]
        assert "80% power" in sentence
        assert "log points" in sentence

    def test_the_sentence_appears_beside_the_negative_finding(self) -> None:
        """§6c requires it adjacent to the finding, not in an appendix.

        Whitespace is collapsed before matching. These documents are hard-wrapped
        at 79 columns, so a phrase spanning a line break is a formatting detail,
        and a test that fails on one reports a missing caveat that is present.
        """
        for name in ("EXECUTIVE_SUMMARY.md", "MODEL_CARD.md"):
            text = " ".join((ROOT / name).read_text(encoding="utf-8").split())
            assert "0.54 log points" in text, name
            assert ("cannot rule out a useful one" in text
                    or "cannot tell you whether it has a useful one" in text), name


class TestCoverageGap:
    def test_a_growth_signal_gets_no_level_variant(self) -> None:
        """§6c: if a variant is not coherent, say so and do not construct one."""
        for name in ("trajectory_signal", "playing_time_growth"):
            spec = coverage.VARIANT_COHERENCE[name]
            assert spec["coherent"] is False
            assert spec["reason"]

    def test_the_level_based_signal_is_the_one_marked_coherent(self) -> None:
        assert coverage.VARIANT_COHERENCE["age_curve_deviation"]["coherent"] is True

    def test_first_season_rows_are_identified_without_nulls_leaking_through(self) -> None:
        panel = pd.DataFrame({"is_first_observed_season": [True, False, None]})
        mask = coverage.first_season_mask(panel)
        assert mask.tolist() == [True, False, False]
        assert mask.dtype == bool


@pytest.mark.skipif(not (cfg.path("reports") / "coverage_gap.json").exists(),
                    reason="coverage gap not computed")
class TestCoverageGapResults:
    @staticmethod
    def _result() -> dict:
        import json
        return json.loads((cfg.path("reports") / "coverage_gap.json")
                          .read_text(encoding="utf-8"))

    def test_the_uncovered_population_is_reported_as_materially_different(self) -> None:
        """If it were the same population the gap would be a completeness
        problem. It is not, and the numbers have to be in the document."""
        contrast = self._result()["population_contrast"]
        first = contrast["first_season"]["obs_log_mv_growth_mean"]
        rest = contrast["not_first_season"]["obs_log_mv_growth_mean"]
        assert first > rest
        assert (contrast["first_season"]["target_mv_doubled_t2_mean"]
                > contrast["not_first_season"]["target_mv_doubled_t2_mean"])

    def test_the_change_based_signals_cover_none_of_it(self) -> None:
        for row in self._result()["coverage_by_signal"]:
            if row["signal"] in ("trajectory_signal", "playing_time_growth"):
                assert row["coverage_first_season"] == 0.0

    def test_a_thin_stratum_reports_that_its_floor_is_not_computable(self) -> None:
        """The first-season stratum carries the larger estimate and two folds.
        Reporting the estimate without that would be the whole trap."""
        stratified = self._result()["stratified_nested_tests"]["age_curve_deviation"]
        thin = stratified["first_season"]["by_outcome"]["mv_growth_t2"]
        assert thin["folds_scored"] <= 3
        assert thin["detection_floor"] is None
        assert "NOT COMPUTABLE" in thin["detection_floor_status"]

    def test_the_better_first_season_result_is_reported_not_buried(self) -> None:
        """§6c: a variant performing better on the first-season population is a
        material finding and must be as prominent as a null."""
        reading = self._result()["stratified_reading"]["age_curve_deviation"]
        assert "LARGER" in reading["reading"]
        assert "not established" in reading["reading"]

    def test_what_remains_uncovered_is_stated(self) -> None:
        assert "remain blind" in self._result()["what_remains_uncovered"]


class TestTheScoreRefusesRatherThanDegrading:
    """The overlay-off configuration returned a pure cheapness ranking under the
    name Opportunity Score, for every row, with no error and no null.

    `score()` built its weighted mean from the components it could find and
    renormalised onto them. Four of the five need Transfermarkt data, so with the
    overlay disabled only acquisition cost survived. A project whose central
    finding is that it cannot show its ordering beats picking cheap players had a
    fallback tier that silently was picking cheap players.

    Labelling the degradation was considered and rejected: a user still sees a
    ranked board, and a ranking still looks like the product. These tests pin the
    refusal.
    """

    @staticmethod
    def _weights():
        return dict(cfg.require("evaluation", "opportunity_score", "weights"))

    def test_the_score_is_withheld_when_a_component_column_is_absent(self) -> None:
        rows = _candidates(80)
        without_overlay = rows.drop(columns=["pred_log_mv_growth", "mv_residual",
                                             "score_sale_t2"])
        values = opportunity.score(without_overlay, self._weights())
        assert values.isna().all(), (
            "a formulation missing components must return nothing, not a "
            "renormalised ranking over whatever remains")

    def test_it_does_not_fall_back_to_the_surviving_component(self) -> None:
        """The specific failure. With only acquisition cost present the old code
        returned the cost rank, fully populated, called the Opportunity Score."""
        rows = _candidates(80)
        cost_only = rows.drop(columns=["pred_log_mv_growth", "mv_residual",
                                       "score_sale_t2", "mv_interval_half_90"],
                              errors="ignore")
        values = opportunity.score(cost_only, self._weights())
        cost_rank = cost_only["guaranteed_compensation"].rank(pct=True)
        assert values.isna().all()
        assert not values.equals(cost_rank)

    def test_a_missing_value_and_a_missing_column_are_handled_differently(self) -> None:
        """A player lacking one value is unscoreable. A formulation lacking one
        column is uncomputable. Collapsing the two is the bug."""
        rows = _candidates(80)
        rows.loc[rows.index[:10], "mv_residual"] = np.nan
        values = opportunity.score(rows, self._weights())
        assert values.iloc[:10].isna().all()
        assert values.iloc[10:].notna().any(), (
            "a missing value must not withhold the whole formulation")

    def test_the_refusal_names_what_is_missing_and_what_still_works(self) -> None:
        rows = _candidates(80).drop(columns=["pred_log_mv_growth", "mv_residual",
                                             "score_sale_t2"])
        out = opportunity.refusals(cfg, rows)
        assert out["refused"] is True
        assert set(out["missing_components"]) >= {"value_growth_rank",
                                                  "undervaluation_rank",
                                                  "sale_likelihood_rank"}
        assert "withheld, not approximated" in out["why"]
        assert "licensing hedge" in out["what_this_tier_is_for"]
        assert any("Track 1" in line for line in out["what_it_still_produces"])

    def test_no_refusal_when_every_component_is_present(self) -> None:
        out = opportunity.refusals(cfg, _candidates(80))
        assert out["refused"] is False

    def test_the_published_score_declares_at_least_the_stated_minimum(self) -> None:
        """No code path may publish a score built from fewer than
        MIN_COMPONENTS. The single-component formulations exist for comparison
        and are never the product."""
        weights = self._weights()
        assert len(weights) >= opportunity.MIN_COMPONENTS, (
            f"the published Opportunity Score declares {len(weights)} "
            f"components, below the stated minimum of "
            f"{opportunity.MIN_COMPONENTS}")

    def test_every_scored_formulation_uses_all_of_its_declared_components(self) -> None:
        """Whatever a formulation declares, it computes with all of it or not at
        all. This is the invariant the renormalisation broke."""
        rows = _candidates(80)
        formulations = {"default": self._weights()}
        for name, alt in cfg.require("evaluation", "opportunity_score",
                                     "alternative_weightings").items():
            formulations[name] = dict(alt)
        formulations["asa_only"] = {c: 1.0 for c in opportunity.ASA_ONLY_COMPONENTS}
        formulations["no_valuation"] = {c: 1.0
                                        for c in opportunity.NO_VALUATION_COMPONENTS}

        for name, weights in formulations.items():
            for drop in list(weights):
                if drop not in opportunity.COMPONENTS:
                    continue
                column = opportunity.COMPONENTS[drop]["column"]
                if column not in rows.columns:
                    continue
                reduced = rows.drop(columns=[column])
                values = opportunity.score(reduced, weights)
                assert values.isna().all(), (
                    f"`{name}` still produced a score with `{drop}` unavailable")


@requires_panel
class TestTheRefusalFiresWithTheOverlayOff:
    """End-to-end, against the real overlay-off panel shape rather than a
    fixture: the columns four of the five components need do not exist there."""

    def test_the_overlay_off_panel_shape_triggers_the_refusal(self) -> None:
        panel = pd.read_parquet(PANEL)
        overlay_supplied = [name for name, spec in opportunity.COMPONENTS.items()
                            if spec["needs_transfermarkt"]]
        columns = [opportunity.COMPONENTS[c]["column"] for c in overlay_supplied]
        without = panel.drop(columns=[c for c in columns if c in panel.columns])

        out = opportunity.refusals(cfg, without)
        assert out["refused"] is True
        weights = dict(cfg.require("evaluation", "opportunity_score", "weights"))
        assert len(out["missing_components"]) == sum(
            1 for c in weights if c in overlay_supplied)

        values = opportunity.score(without, weights)
        assert values.isna().all()
