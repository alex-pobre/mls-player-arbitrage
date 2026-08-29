"""Tests for the Phase 7 product layer.

The failure mode here is different from the modelling layers. A wrong metric is
visible; a *plausible* product output is not. Comparables that look reasonable
and are not, an explanation phrased causally, a percentage where a rank belongs —
each produces a page a reader would believe. Each has a test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.product import comparables, explain, scouting
from src.utils.config import load_config

cfg = load_config()
ROOT = Path(__file__).resolve().parents[1]
SCORED = cfg.path("processed") / "opportunity_scores.parquet"

requires_scored = pytest.mark.skipif(
    not SCORED.exists(),
    reason="scored panel not built -- run python -m src.evaluation.opportunity",
)


def _panel(seasons=(2017, 2018, 2019, 2020, 2021, 2022, 2023), per_season=60):
    rng = np.random.default_rng(11)
    rows = []
    for season in seasons:
        for i in range(per_season):
            rows.append({
                "player_id": f"p{season}_{i:03d}",
                "player_name": f"Player {season}-{i}",
                "season": season,
                "scored_fold": season >= 2019,
                "general_position": ["CB", "FB", "CM", "W", "ST", "DM"][i % 6],
                "age_at_league_year_end": float(rng.uniform(18, 34)),
                "minutes_played": float(rng.integers(500, 3000)),
                "minutes_share_of_available": float(rng.uniform(0.2, 1.0)),
                "ga_total_p90": float(rng.normal(0, 0.2)),
                "xgoals_plus_xassists_p90": float(rng.uniform(0, 0.6)),
                "guaranteed_compensation": float(rng.lognormal(12, 0.8)),
                "market_value_eur": float(rng.lognormal(13, 1.0)) if i % 3 else None,
                "obs_log_mv_growth": float(rng.normal(0.1, 0.6)) if i % 3 else None,
                "target_mv_doubled_t2": bool(rng.random() > 0.8) if i % 3 else None,
                "target_any_fee_transfer_t2": bool(rng.random() > 0.85),
                "is_first_observed_season": i % 7 == 0,
                "opportunity_score": float(rng.uniform(0, 1)),
                "score_sale_t2": float(rng.uniform(0, 1)),
                "pred_log_mv_t2": float(rng.normal(13.5, 1.0)),
                "mv_interval_low_90": 12.0,
                "mv_interval_high_90": 15.0,
                "mv_interval_multiple_90": float(rng.uniform(3, 40)),
                "prediction_date": pd.Timestamp(f"{season + 1}-02-01"),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# comparables -- brief §36, METHODOLOGY §23.5
# --------------------------------------------------------------------------

class TestComparablesArePointInTime:
    def test_no_comparable_comes_from_a_season_whose_outcome_was_not_yet_known(self) -> None:
        """The subtle half of §23.5. A comparable from S-1 has a T+2 outcome
        that had not happened at the target's prediction date."""
        panel = _panel()
        target = panel[(panel["season"] == 2023)].iloc[0]
        out = comparables.find(cfg, panel, target["player_id"], 2023)
        assert out["found"]
        assert max(c["season"] for c in out["comparables"]) <= 2023 - comparables.MIN_SEASON_GAP

    def test_the_target_himself_is_never_his_own_comparable(self) -> None:
        panel = _panel()
        target = panel[panel["season"] == 2023].iloc[0]
        out = comparables.find(cfg, panel, target["player_id"], 2023)
        assert all(c["player_name"] != target["player_name"]
                   for c in out["comparables"])

    def test_position_is_required_to_match(self) -> None:
        """Style is not observable here, so a cross-position similarity would be
        a number with no soccer behind it."""
        panel = _panel()
        target = panel[panel["season"] == 2023].iloc[3]
        out = comparables.find(cfg, panel, target["player_id"], 2023)
        pool = panel[panel["season"] <= 2021]
        for c in out["comparables"]:
            match = pool[(pool["player_name"] == c["player_name"])]
            assert match.iloc[0]["general_position"] == target["general_position"]


class TestTheStandardisationBugCannotReturn:
    """The target was z-scored against a group containing only himself, so every
    one of his standardised features came out as 0.0 and the "nearest" players
    were simply those closest to their own season's average. It produced five
    plausible names for a 22-year-old, four of them aged 26 to 29, and nothing
    in the output looked wrong."""

    def test_an_extreme_target_does_not_standardise_to_the_average(self) -> None:
        panel = _panel()
        mask = (panel["season"] == 2023)
        # Make one player unmistakably young and cheap.
        idx = panel[mask].index[0]
        panel.loc[idx, "age_at_league_year_end"] = 18.5
        panel.loc[idx, "guaranteed_compensation"] = 60_000.0
        target = panel.loc[idx]

        out = comparables.find(cfg, panel, target["player_id"], 2023)
        assert out["found"]
        ages = [c["age"] for c in out["comparables"]]
        assert np.mean(ages) < panel["age_at_league_year_end"].mean(), (
            "an 18-year-old's comparables should skew young; if the target "
            "standardised to zero they would skew to the population mean")

    def test_a_target_season_with_too_few_players_is_refused(self) -> None:
        """A within-season z-score on a handful of rows describes the season's
        thinness, not the player."""
        panel = _panel(seasons=(2017, 2018, 2019, 2020, 2021), per_season=60)
        thin = _panel(seasons=(2023,), per_season=5)
        combined = pd.concat([panel, thin], ignore_index=True)
        target = thin.iloc[0]
        out = comparables.find(cfg, combined, target["player_id"], 2023)
        assert out["found"] is False
        assert "standardisation" in out["reason"]

    def test_a_target_missing_a_feature_is_refused_rather_than_imputed(self) -> None:
        panel = _panel()
        idx = panel[panel["season"] == 2023].index[0]
        panel.loc[idx, "ga_total_p90"] = np.nan
        out = comparables.find(cfg, panel, panel.loc[idx, "player_id"], 2023)
        assert out["found"] is False


class TestComparablesShowWhatHappenedNext:
    def test_each_comparable_carries_its_subsequent_trajectory(self) -> None:
        """A similarity score alone is a curiosity."""
        panel = _panel()
        target = panel[panel["season"] == 2023].iloc[1]
        out = comparables.find(cfg, panel, target["player_id"], 2023)
        for c in out["comparables"]:
            assert "subsequent_value_multiple" in c and "broke_out" in c

    def test_missing_outcomes_are_counted_not_hidden(self) -> None:
        panel = _panel()
        target = panel[panel["season"] == 2023].iloc[1]
        out = comparables.find(cfg, panel, target["player_id"], 2023)
        assert out["summary"]["n_with_observed_outcome"] <= len(out["comparables"])
        assert "coverage gap" in out["caveat"]


# --------------------------------------------------------------------------
# explainability -- brief §28
# --------------------------------------------------------------------------

class TestExplanationsAreNeverCausal:
    def test_the_phrasing_is_associational_and_generated(self) -> None:
        """§28 forbids causal wording. Generating it removes the opportunity to
        write a causal sentence at a call site."""
        assert "associates" in explain.POSITIVE and "associates" in explain.NEGATIVE
        for template in (explain.POSITIVE, explain.NEGATIVE):
            lowered = template.lower()
            assert "caused" not in lowered and "because" not in lowered

    def test_no_module_in_the_product_layer_writes_a_causal_claim(self) -> None:
        banned = ("caused the player", "causes his value", "makes him worth",
                  "because he is worth")
        for path in sorted((ROOT / "src" / "product").rglob("*.py")):
            text = path.read_text(encoding="utf-8").lower()
            for phrase in banned:
                assert phrase not in text, f"{path.name}: {phrase}"

    def test_contributions_are_grouped_because_the_features_are_correlated(self) -> None:
        block = {
            "player_ids": ["a"],
            "feature_names": ["guaranteed_compensation", "market_value_eur",
                              "age_at_league_year_end", "minutes_played"],
            "shap": np.array([[0.3, 0.2, -0.4, 0.1]]),
            "base_value": 13.0,
            "predictions": np.array([13.2]),
        }
        out = explain.explain_player(block, "a")
        assert out["available"]
        factors = [f["factor"] for f in out["why_the_model_likes_him"]]
        assert "guaranteed_compensation" not in factors, (
            "§19 measured variance inflation severe enough that a single "
            "column's share is not separable from its neighbours'")
        assert "§19" in out["attribution_caveat"]

    def test_a_player_absent_from_the_block_is_reported_not_guessed(self) -> None:
        block = {"player_ids": ["a"], "feature_names": ["x"],
                 "shap": np.array([[0.1]]), "base_value": 1.0,
                 "predictions": np.array([1.1])}
        assert explain.explain_player(block, "zzz")["available"] is False


@requires_scored
class TestShapIsTheModelsOwnArithmetic:
    def test_contributions_plus_base_equal_the_prediction(self) -> None:
        """An explanation produced by a surrogate explains the surrogate, and a
        reader cannot tell. This identity is what says these are not that."""
        frame = pd.read_parquet(cfg.path("processed") / "model_frame.parquet")
        block = explain.contributions_for_season(cfg, frame, scouting.TARGET, 2023)
        if block is None:
            pytest.skip("no contributions available")
        reconstructed = block["shap"].sum(axis=1) + block["base_value"]
        assert np.allclose(reconstructed, block["predictions"], atol=1e-6)


# --------------------------------------------------------------------------
# the scouting report -- brief §37, METHODOLOGY §23.3 and §23.4
# --------------------------------------------------------------------------

class TestScoutingReport:
    def test_the_sale_likelihood_is_a_decile_never_a_percentage(self) -> None:
        """§17.3. Brier skill +0.041 means the number attached to the ordering
        is not a probability."""
        panel = _panel()
        season_rows = panel[panel["season"] == 2023]
        report = scouting.build_report(cfg, panel, season_rows,
                                       season_rows.iloc[0], None)
        assert 1 <= report["model"]["sale_likelihood_decile"] <= 10
        assert "probability" not in json.dumps(report["model"]).lower() or \
               "not a" in json.dumps(report["model"]).lower()

    def test_every_projected_value_carries_an_interval(self) -> None:
        panel = _panel()
        season_rows = panel[panel["season"] == 2023]
        report = scouting.build_report(cfg, panel, season_rows,
                                       season_rows.iloc[0], None)
        assert report["model"]["projected_market_value_t2"] is not None
        assert report["model"]["projected_90_interval"] is not None

    def test_a_first_season_player_is_told_the_signals_do_not_cover_him(self) -> None:
        """§23.4: limitations are per player, not generic."""
        panel = _panel()
        season_rows = panel[panel["season"] == 2023]
        first = season_rows[season_rows["is_first_observed_season"]].iloc[0]
        report = scouting.build_report(cfg, panel, season_rows, first, None)
        assert any("First observed MLS season" in line
                   for line in report["data_limitations"])
        assert any("BEFORE MLS" in q for q in report["scouting_questions"])

    def test_a_player_without_a_market_value_is_told_so(self) -> None:
        panel = _panel()
        season_rows = panel[panel["season"] == 2023].copy()
        row = season_rows.iloc[0].copy()
        row["market_value_eur"] = np.nan
        report = scouting.build_report(cfg, panel, season_rows, row, None)
        assert any("No external market valuation" in line
                   for line in report["data_limitations"])

    def test_the_detection_floor_appears_in_every_report(self) -> None:
        """The evaluation's own limit belongs where a recommendation is read."""
        panel = _panel()
        season_rows = panel[panel["season"] == 2023]
        report = scouting.build_report(cfg, panel, season_rows,
                                       season_rows.iloc[0], None)
        assert any("0.54 log points" in line for line in report["data_limitations"])

    def test_the_report_says_it_does_not_replace_scouting(self) -> None:
        panel = _panel()
        season_rows = panel[panel["season"] == 2023]
        report = scouting.build_report(cfg, panel, season_rows,
                                       season_rows.iloc[0], None)
        assert "does not replace scouting" in report["closing"]


@requires_scored
class TestBuiltScoutingReports:
    @staticmethod
    def _out() -> dict:
        path = cfg.path("reports") / "scouting_reports.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_unscoreable_players_are_counted_rather_than_omitted_silently(self) -> None:
        """§23.3: omission is a selection the reader cannot see."""
        out = self._out()
        assert out["unscoreable_players"] > 0
        assert "not by assessment" in out["unscoreable_note"]

    def test_every_report_carries_comparables_and_limitations(self) -> None:
        for report in self._out()["reports"]:
            assert report["comparables"]["found"] in (True, False)
            assert len(report["data_limitations"]) >= 2
            assert len(report["scouting_questions"]) >= 3
