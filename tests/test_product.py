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


# --------------------------------------------------------------------------
# the dashboard -- brief §39, METHODOLOGY §23.1 and §23.2
# --------------------------------------------------------------------------

DASHBOARD = cfg.path("reports") / "dashboard.html"

requires_dashboard = pytest.mark.skipif(
    not DASHBOARD.exists(),
    reason="dashboard not built -- run python -m src.product.dashboard",
)


def _board_section() -> str:
    """Only the Opportunity Board, so 'it is elsewhere on the page' cannot pass.

    Whitespace is collapsed because the generated HTML wraps mid-sentence, and
    an assertion that fails on a line break rather than on a missing caveat
    teaches nobody anything.
    """
    text = DASHBOARD.read_text(encoding="utf-8")
    board = text.split("<section id='board'")[1].split("</section>")[0]
    return " ".join(board.split())


@requires_dashboard
class TestTheBoardCarriesItsOwnCaveats:
    """§23.1. The person who most needs the caveat is the person least likely to
    open a methodology tab, so the caveats are rendered into the board itself
    and these tests fail if a later edit moves them."""

    def test_the_detection_floor_is_on_the_board(self) -> None:
        board = _board_section()
        assert "0.54" in board and "72%" in board
        assert "+0.04" in board

    def test_the_interval_width_is_on_the_board(self) -> None:
        board = _board_section()
        assert "4.6" in board and "8.7" in board

    def test_the_weighting_sensitivity_is_on_the_board(self) -> None:
        board = _board_section()
        assert "0.96" in board and "0.38" in board

    def test_the_caveats_precede_the_table(self) -> None:
        """Below the ranking is not the same as with it."""
        board = _board_section()
        assert board.index("0.54") < board.index("<table"), (
            "the disclosures must come before the table a reader scans")

    def test_the_churn_table_names_players_not_just_a_coefficient(self) -> None:
        """§23.2: '0.38 overlap' is a number a reader nods at; 'eleven of these
        twenty are not in the list under an equal weighting' is not."""
        board = _board_section()
        assert "Players it drops" in board and "Players it adds" in board


@requires_dashboard
class TestTheDashboardDoesNotOverclaim:
    def test_the_forbidden_phrasing_appears_only_inside_its_own_negation(self) -> None:
        """§23.7 forbids "no undervaluation signal was found". Checked as a
        claim rather than a string, because the correct framing necessarily
        quotes the incorrect one in order to reject it."""
        text = DASHBOARD.read_text(encoding="utf-8").lower()
        index = 0
        while True:
            index = text.find("no undervaluation signal", index)
            if index == -1:
                break
            window = text[max(0, index - 60):index]
            assert "not that" in window or "is not" in window, (
                f"unqualified use of the forbidden phrasing near: "
                f"{text[max(0, index - 60):index + 60]!r}")
            index += 1

    def test_no_sale_probability_is_shown_as_a_percentage(self) -> None:
        """§17.3 — the classifier ranks and does not measure."""
        board = _board_section()
        assert "Sale decile" in board
        assert "breakout probability" not in board.lower()

    def test_the_board_flags_rows_the_model_serves_poorly(self) -> None:
        board = _board_section()
        for flag in ("first MLS season", "interval uninformative"):
            assert flag in board

    def test_the_board_states_who_it_could_not_rank_at_all(self) -> None:
        """§23.3, promoted to a disclosure at the Phase 7 gate.

        A player without a market valuation is not at the bottom of this
        ranking. He is absent from it, because three of the score's five
        components need one. The `no valuation` row flag can never fire on the
        board for that reason, so the count is the test -- and it sits with the
        other disclosures, above the table, because it is a scope limit on the
        ranking rather than a caveat about it.
        """
        board = _board_section()
        assert "cannot be ranked at all" in board
        assert "cheaper ones" in board
        assert "110 of 559" in board
        assert board.index("cannot be ranked at all") < board.index("<table"), (
            "the scope limit belongs above the ranking, not below it")

    def test_the_board_names_the_weighting_churn_rather_than_a_coefficient(self) -> None:
        """Kept in names at the Phase 7 gate's instruction: '7 of these 20 names
        change' is a sentence a reader acts on and '0.38 overlap' is one they
        nod at."""
        board = _board_section()
        assert "7 of these 20" in board and "19 of 20" in board

    def test_the_overview_states_the_result_at_the_required_precision(self) -> None:
        text = DASHBOARD.read_text(encoding="utf-8")
        overview = text.split("<section id='overview'")[1].split("</section>")[0]
        assert "could not have detected one of useful size" in overview
        assert "bounds the effect from above" in overview


@requires_dashboard
class TestDisclosuresCannotDriftFromTheAnalysis:
    """The three numbers live in config so the dashboard and the documents cite
    one source. This is what stops that source going stale."""

    @staticmethod
    def _read(name: str) -> dict:
        return json.loads((cfg.path("reports") / name).read_text(encoding="utf-8"))

    def test_the_detection_floor_matches_the_computed_one(self) -> None:
        d = cfg.require("evaluation", "product", "disclosures")
        floor = self._read("detection_floor.json")["headline"]
        assert d["detection_floor_log_points"] == pytest.approx(
            floor["mde_log_points"], abs=0.005)
        assert d["detection_floor_pct_end_value"] == pytest.approx(
            floor["mde_pct_end_value"], abs=1.0)
        assert d["observed_edge_vs_cheapest"] == pytest.approx(
            floor["observed_difference"], abs=0.005)

    def test_the_interval_widths_match_the_model_results(self) -> None:
        d = cfg.require("evaluation", "product", "disclosures")
        results = self._read("model_results.json")["by_target"]
        comp = results["target_log_comp_t2"]["uncertainty"]["summary"]
        mv = results["target_log_mv_t2"]["uncertainty"]["summary"]
        assert d["interval_multiple_comp_90"] == pytest.approx(
            comp["90_constant_width"]["median_width_as_multiple"], abs=0.05)
        assert d["interval_multiple_mv_90"] == pytest.approx(
            mv["90_constant_width"]["median_width_as_multiple"], abs=0.05)

    def test_the_overlap_figures_match_the_robustness_report(self) -> None:
        d = cfg.require("evaluation", "product", "disclosures")
        families = self._read("robustness.json")["verdict"]["by_family"]
        assert d["overlap_input_noise"] == pytest.approx(
            families["input_noise"]["mean_overlap"], abs=0.02)
        assert d["overlap_weighting"] == pytest.approx(
            families["weighting"]["mean_overlap"], abs=0.02)


@requires_dashboard
class TestDashboardStructure:
    def test_every_page_the_brief_asks_for_is_present(self) -> None:
        text = DASHBOARD.read_text(encoding="utf-8")
        for page in ("overview", "board", "profile", "map", "development",
                     "performance", "explain", "comparables", "methodology"):
            assert f"<section id='{page}'" in text, page

    def test_player_names_are_escaped(self) -> None:
        """Names come from a third-party dataset and land in HTML."""
        source = (ROOT / "src" / "product" / "dashboard.py").read_text(encoding="utf-8")
        assert "html.escape" in source
        assert "import html" in source
