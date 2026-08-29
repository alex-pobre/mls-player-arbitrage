"""Tests for the Phase 5 modelling layer.

The things that would be expensive to get wrong here are not the metrics — a
wrong R² is visible — but the machinery around them: a fold that trains on the
future, a baseline that quietly picks its own test set, a JSON encoder that
turns a failed check into a passed one. Those produce plausible documents, which
is why each has a test.
"""

from __future__ import annotations

import ast
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import quality
from src.models import baselines, design, validation
from src.utils.config import Config
from src.utils import jsonio

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# folds
# --------------------------------------------------------------------------

class TestRollingOrigin:
    def test_training_seasons_always_precede_the_test_season(self) -> None:
        """The one property that makes this temporal validation rather than
        cross-validation with extra steps."""
        for fold in validation.rolling_origin(list(range(2015, 2024))):
            assert max(fold.train_seasons) < fold.test_season

    def test_the_window_expands_rather_than_slides(self) -> None:
        folds = validation.rolling_origin(list(range(2015, 2024)))
        for earlier, later in zip(folds, folds[1:]):
            assert set(earlier.train_seasons) < set(later.train_seasons)
            assert later.train_seasons[0] == earlier.train_seasons[0]

    def test_no_fold_is_scored_without_enough_history(self) -> None:
        folds = validation.rolling_origin(list(range(2015, 2024)))
        assert all(len(f.train_seasons) >= validation.MIN_TRAIN_SEASONS
                   for f in folds)

    def test_too_few_seasons_yields_no_folds_rather_than_a_bad_one(self) -> None:
        assert validation.rolling_origin([2015, 2016]) == []


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

class TestMetrics:
    def test_r2_can_be_negative_and_is_not_clipped(self) -> None:
        """A model worse than predicting the mean is a result worth stating.
        Clipping at zero would hide the baseline failures this project found."""
        y = np.array([1.0, 2.0, 3.0, 4.0])
        m = validation.regression_metrics(y, np.array([4.0, 3.0, 2.0, 1.0]))
        assert m["r2"] < 0

    def test_a_single_class_fold_reports_no_auc_rather_than_a_number(self) -> None:
        m = validation.classification_metrics(np.zeros(100), np.random.rand(100))
        assert m["auc"] is None

    def test_perfect_ranking_scores_one(self) -> None:
        y = np.array([0, 0, 1, 1])
        assert validation.classification_metrics(y, np.array([.1, .2, .8, .9]))["auc"] == 1.0


class TestFoldMetricsCarryCoverage:
    def test_coverage_is_in_the_same_row_as_the_metrics(self) -> None:
        """METHODOLOGY §15.2 requires adjacency, not proximity. If coverage ever
        moves to its own table, this fails."""
        folds = validation.rolling_origin(list(range(2015, 2021)))
        y = {f.test_season: np.random.rand(100) for f in folds}
        p = {f.test_season: np.random.rand(100) for f in folds}
        coverage = pd.Series({s: 0.5 for s in range(2015, 2021)})
        table = validation.fold_metrics("regression", folds, y, p, coverage)
        assert "label_coverage" in table.columns
        assert {"r2", "mae", "rmse"} <= set(table.columns)
        assert table["label_coverage"].notna().all()


# --------------------------------------------------------------------------
# the design matrix
# --------------------------------------------------------------------------

class TestDesignExclusions:
    def test_identity_columns_are_kept_out(self) -> None:
        """Safe to know, still not modelled. A club id lets a model learn
        'Atlanta players get sold' rather than 'players like this get sold'."""
        for column in ("team_id", "nationality", "season"):
            assert column in design.EXCLUDED_FROM_DESIGN

    def test_every_exclusion_states_a_reason(self) -> None:
        for column, reason in design.EXCLUDED_FROM_DESIGN.items():
            assert len(reason) > 40, f"{column} is excluded without a real reason"

    def test_career_level_position_is_excluded_but_season_level_is_not(self) -> None:
        assert "primary_general_position" in design.EXCLUDED_FROM_DESIGN
        assert "general_position" not in design.EXCLUDED_FROM_DESIGN
        assert "general_position" in design.CATEGORICAL


class TestDuplicateColumnsAreDroppedFromTheDesign:
    """The panel may carry two columns that correlate at 1.000. A design matrix
    may not, because then a coefficient on either is arbitrary and a variance
    inflation factor is meaningless — the first Phase 5 run produced VIFs of
    1.5e15 before this existed."""

    def _rows(self):
        rng = np.random.default_rng(3)
        a = rng.normal(size=300)
        return pd.DataFrame({
            "keep_me": a,
            "exact_copy": a * 2 + 1,          # r = 1.000
            "close_but_not_a_copy": a + rng.normal(scale=0.3, size=300),
            "independent": rng.normal(size=300),
        })

    def test_an_exact_duplicate_is_dropped(self) -> None:
        dropped = design._duplicate_columns(self._rows(), list(self._rows().columns))
        assert "exact_copy" in dropped
        assert "keep_me" not in dropped

    def test_the_reason_names_the_column_it_duplicates(self) -> None:
        """A reader of the results should see WHICH column it duplicated, not
        merely that something was removed."""
        dropped = design._duplicate_columns(self._rows(), list(self._rows().columns))
        assert "`keep_me`" in dropped["exact_copy"]

    def test_a_merely_high_correlation_is_kept(self) -> None:
        """0.997 is two columns. Brief §19's audit reports it; it is not a
        deletion."""
        rows = self._rows()
        dropped = design._duplicate_columns(rows, list(rows.columns))
        assert "close_but_not_a_copy" not in dropped
        assert "independent" not in dropped

    def test_the_season_index_cannot_reach_a_model_by_another_name(self) -> None:
        """`season` is excluded so a model cannot extrapolate a time trend.
        `salary_season` correlates with it at 1.000, and leaving that in would
        have been a rule with a hole in it."""
        assert "salary_season" in design.EXCLUDED_FROM_DESIGN
        assert "season" in design.EXCLUDED_FROM_DESIGN


class TestPreparation:
    def _frames(self):
        train = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [1.0, 1.0, 1.0, 1.0],
                              "pos": ["CM", "ST", "CM", "W"]})
        test = pd.DataFrame({"a": [np.nan, 3.0], "b": [2.0, 2.0],
                             "pos": ["CM", "GK"]})
        return train, test

    def test_the_median_comes_from_training_only(self) -> None:
        """Computing it over both folds would let a test fold's own
        distribution decide how its gaps are filled."""
        train, test = self._frames()
        tr, te = design.prepare_linear(train, test, ["a", "b"], ["pos"])
        # Training median of a is median(1,2,4) = 2.0, not median(1,2,3,4) = 2.5.
        assert tr.loc[2, "a"] == pytest.approx(2.0)
        assert te.loc[0, "a"] == pytest.approx(2.0)

    def test_missingness_gets_its_own_indicator(self) -> None:
        train, test = self._frames()
        tr, te = design.prepare_linear(train, test, ["a", "b"], ["pos"])
        assert "a__missing" in tr.columns
        assert tr["a__missing"].tolist() == [0.0, 0.0, 1.0, 0.0]
        assert te["a__missing"].tolist() == [1.0, 0.0]

    def test_a_level_seen_only_in_test_does_not_misalign_the_columns(self) -> None:
        """One-hot encoding inside a fold can produce a level on one side and
        not the other. Silently misaligned columns produce plausible numbers."""
        train, test = self._frames()
        tr, te = design.prepare_linear(train, test, ["a", "b"], ["pos"])
        assert list(tr.columns) == list(te.columns)
        assert "pos_GK" in tr.columns and tr["pos_GK"].sum() == 0

    def test_trees_keep_their_nulls(self) -> None:
        """LightGBM learns a split direction for missing values, which is more
        expressive than an imputed median."""
        train, test = self._frames()
        tr, te = design.prepare_tree(train, test, ["pos"])
        assert tr["a"].isna().any()
        assert te["a"].isna().any()


# --------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------

class TestBaselines:
    def test_the_primary_bar_is_the_fitted_as_of_value(self) -> None:
        """Not the carried one, which scored -0.40 and would have been a straw
        man, and not the lagged one, which is weaker."""
        assert baselines.primary_baseline("target_log_comp_t2") == \
            "salary_at_prediction_date_fitted"
        assert baselines.primary_baseline("target_log_mv_t2") == \
            "market_value_at_prediction_date_fitted"

    def test_a_target_with_no_persistence_pairing_falls_back(self) -> None:
        """'Did he move before' is not the same quantity as 'will he move', so
        the transfer target gets no persistence baseline."""
        assert baselines.primary_baseline("target_any_fee_transfer_t2") == \
            "age_and_performance"

    def test_a_persistence_baseline_predicts_every_test_row(self) -> None:
        """Scoring it only where the earlier value happens to exist would let
        the baseline pick its own test set, and flatter it."""
        n = 200
        frame = pd.DataFrame({
            "guaranteed_compensation": [np.nan if i % 3 == 0 else 100_000.0 + i
                                        for i in range(n)],
        })
        y = pd.Series(np.log1p(np.arange(n) + 100_000.0))
        train_idx, test_idx = np.arange(150), np.arange(150, n)
        carried, fitted = baselines.persistence(
            frame, y, "regression", "guaranteed_compensation", train_idx, test_idx)
        assert len(carried) == len(test_idx) and np.isfinite(carried).all()
        assert len(fitted) == len(test_idx) and np.isfinite(fitted).all()

    def test_baselines_are_recognised_as_baselines(self) -> None:
        """`best_model` must never select a baseline, or the gate comparison
        becomes a baseline against itself."""
        for name in ("trivial", "age_and_performance",
                     "salary_at_prediction_date_fitted",
                     "market_value_one_year_earlier_carried"):
            assert baselines.is_baseline(name)
        for name in ("ridge", "lightgbm", "elastic_net", "logistic"):
            assert not baselines.is_baseline(name)


# --------------------------------------------------------------------------
# the JSON bug that inverted a conclusion
# --------------------------------------------------------------------------

class TestJsonEncoding:
    """A numpy False became the string "False", which is truthy, and a coverage
    check that had FAILED rendered as passed. No exception, no warning."""

    def test_numpy_false_survives_a_round_trip_as_false(self) -> None:
        payload = {"trend_survives": np.bool_(False)}
        back = json.loads(jsonio.dumps(payload))
        assert back["trend_survives"] is False
        assert not back["trend_survives"], (
            "the whole bug: a truthy value where a falsy one was meant")

    def test_numpy_scalars_become_python_scalars(self) -> None:
        back = json.loads(jsonio.dumps({
            "i": np.int64(3), "f": np.float64(1.5), "b": np.bool_(True),
            "a": np.array([1, 2])}))
        assert back == {"i": 3, "f": 1.5, "b": True, "a": [1, 2]}
        assert isinstance(back["i"], int) and isinstance(back["b"], bool)

    def test_non_finite_floats_become_null_not_the_string_nan(self) -> None:
        back = json.loads(jsonio.dumps({"x": np.float64("nan"),
                                        "y": np.float64("inf")}))
        assert back == {"x": None, "y": None}

    def test_an_unknown_type_raises_rather_than_being_stringified(self) -> None:
        """Stringifying is what caused the bug. An unrecognised type in a
        results document is something to fix, not to repr."""
        class Opaque:
            pass
        with pytest.raises(TypeError, match="not JSON-serialisable"):
            jsonio.dumps({"x": Opaque()})


# --------------------------------------------------------------------------
# the confound machinery
# --------------------------------------------------------------------------

class TestCoverageConfound:
    def _inputs(self, r2_by_season):
        """Deterministic, so a fixture's own noise cannot decide the verdict.

        Each fold gets predictions whose R2 is EXACTLY the requested value:
        y is a fixed vector, and the prediction is y shrunk toward its mean by
        the factor that produces that R2.
        """
        folds = validation.rolling_origin(list(range(2015, 2022)))
        seasons = [f.test_season for f in folds]
        rng = np.random.default_rng(0)
        y = rng.normal(size=200)
        y = (y - y.mean()) / y.std()
        y_true, y_pred, rank = {}, {}, {}
        for s in seasons:
            shrink = np.sqrt(max(r2_by_season[s], 0.0))
            y_true[s] = y.copy()
            y_pred[s] = shrink * y
            rank[s] = np.arange(len(y), dtype=float)
        return folds, y_true, y_pred, rank, seasons

    def test_a_flat_metric_is_reported_as_immaterial(self) -> None:
        seasons = list(range(2019, 2022))
        folds, y_true, y_pred, rank, _ = self._inputs({s: 0.64 for s in seasons})
        coverage = pd.Series({s: 0.6 for s in range(2015, 2022)})
        out = validation.coverage_matched_comparison(
            "regression", folds, y_true, y_pred, coverage, rank, seed=0)
        assert out["applicable"]
        assert out["trend_is_material"] is False
        assert isinstance(out["trend_survives"], bool)

    def test_the_reported_verdict_is_a_real_boolean(self) -> None:
        """Not np.bool_, which json.dumps(default=str) turned into a string."""
        seasons = list(range(2019, 2022))
        folds, y_true, y_pred, rank, _ = self._inputs({s: 0.64 for s in seasons})
        coverage = pd.Series({s: 0.6 for s in range(2015, 2022)})
        out = validation.coverage_matched_comparison(
            "regression", folds, y_true, y_pred, coverage, rank, seed=0)
        assert type(out["trend_survives"]) is bool
        assert type(out["trend_is_material"]) is bool

    def test_panel_and_test_fold_coverage_ranges_are_reported_separately(self) -> None:
        """Track 2 spans 23%-67% across the panel but only 54%-67% across the
        scored folds, because the thin seasons are only ever training data.
        Quoting the panel range as the range validation sees overstates it."""
        seasons = list(range(2019, 2022))
        folds, y_true, y_pred, rank, _ = self._inputs({s: 0.64 for s in seasons})
        coverage = pd.Series({2015: 0.23, 2016: 0.3, 2017: 0.4, 2018: 0.5,
                              2019: 0.55, 2020: 0.6, 2021: 0.67})
        out = validation.coverage_matched_comparison(
            "regression", folds, y_true, y_pred, coverage, rank, seed=0)
        assert out["panel_coverage_range"] == [0.23, 0.67]
        assert out["test_fold_coverage_range"][0] > out["panel_coverage_range"][0]


class TestCompositionShift:
    def test_a_stable_labelled_set_shows_a_small_standardised_difference(self) -> None:
        rng = np.random.default_rng(1)
        rows = []
        for season in range(2015, 2020):
            for i in range(200):
                rows.append({"season": season, "in_population": True,
                             "horizon_reached_t2": True,
                             "minutes_played": rng.normal(1500, 400),
                             "t": 1.0 if i % 2 else np.nan})
        frame = pd.DataFrame(rows)
        out = validation.composition_shift(frame, "t", 2, ["minutes_played"])
        assert abs(out["drift"]["minutes_played"]["smd_first"]) < 0.3

    def test_a_drifting_labelled_set_is_detected(self) -> None:
        """Rising coverage that adds a systematically different population is a
        different problem from rising coverage that adds more of the same."""
        rng = np.random.default_rng(2)
        rows = []
        for k, season in enumerate(range(2015, 2020)):
            for i in range(300):
                minutes = rng.normal(1500, 300)
                # Labelling probability rises with minutes, increasingly so.
                p = 0.3 + 0.15 * k * (minutes > 1500)
                rows.append({"season": season, "in_population": True,
                             "horizon_reached_t2": True,
                             "minutes_played": minutes,
                             "t": 1.0 if rng.random() < p else np.nan})
        frame = pd.DataFrame(rows)
        out = validation.composition_shift(frame, "t", 2, ["minutes_played"])
        drift = out["drift"]["minutes_played"]
        assert drift["smd_last"] > drift["smd_first"]
        assert drift["range"] > 0.1


# --------------------------------------------------------------------------
# the same fault, tested as a CLASS rather than as an instance
# --------------------------------------------------------------------------

def tmp_json(payload: dict, *, allow_nan: bool = False) -> Path:
    """Write a document to a temporary file and return its path."""
    p = Path(tempfile.mkdtemp()) / "document.json"
    p.write_text(json.dumps(payload, allow_nan=allow_nan), encoding="utf-8")
    return p


def _quality_report_over(documents: dict[str, dict]) -> "quality.QualityReport":
    """Run DQ-022 against a reports directory containing exactly `documents`.

    Paths in `Config.path` are resolved as `project_root() / rel`, and joining
    an absolute path discards the left side -- so absolute paths here point the
    check at a scratch directory without touching the repository's own.
    """
    root = Path(tempfile.mkdtemp())
    for name, payload in documents.items():
        (root / name).write_text(json.dumps(payload), encoding="utf-8")
    cfg = Config(raw={"paths": {"reports": str(root), "processed": str(root),
                                "interim": str(root)}},
                 source_path=Path("test"))
    rep = quality.QualityReport(cfg)
    quality.check_serialised_verdicts(cfg, rep)
    return rep


class TestNoScalarReachesASerialiserAsAString:
    """The Phase 5 gate response asked for this specifically: the fix touched 15
    call sites, and 15 fixed call sites is not a guarantee about the sixteenth.

    Three rules, each catching what the others cannot -- the writer, the code,
    and the documents on disk."""

    def test_a_deeply_nested_numpy_scalar_is_converted_not_stringified(self) -> None:
        """The instance was at depth 1. Nothing about the fault is shallow."""
        payload = {"a": [{"b": {"c": [np.bool_(False), np.float64(2.0),
                                      np.int64(7)]}}]}
        back = json.loads(jsonio.dumps(payload))
        leaves = back["a"][0]["b"]["c"]
        assert leaves == [False, 2.0, 7]
        assert all(not isinstance(v, str) for v in leaves)

    def test_the_writer_leaves_no_stringified_scalar_anywhere(self) -> None:
        """`sanitise` is the fix; this asserts the fix's output, not its code."""
        payload = {"verdicts": {"trend_survives": np.bool_(False),
                                "calibrated": np.bool_(True)},
                   "values": np.array([np.float64("nan"), 1.0])}
        assert jsonio.find_stringified_scalars(json.loads(jsonio.dumps(payload))) == []

    def test_the_detector_catches_the_original_fault(self) -> None:
        """`json.dumps(default=str)` on the exact structure that failed. If this
        ever stops finding it, the detector has stopped working."""
        corrupted = json.loads(json.dumps({"trend_survives": np.bool_(False)},
                                          default=str))
        assert corrupted["trend_survives"] == "False"
        assert corrupted["trend_survives"], "the bug: a truthy value, silently"

        found = jsonio.find_stringified_scalars(corrupted)
        assert len(found) == 1
        assert found[0]["path"] == "$.trend_survives"

    def test_a_declared_boolean_field_holding_prose_is_caught(self) -> None:
        """A verdict does not have to be the string "False" to be broken. The
        value-based rule cannot see this one; the declared-field rule can."""
        found = jsonio.find_stringified_scalars({"calibrated": "yes, mostly"})
        assert len(found) == 1
        assert "declared boolean" in found[0]["reason"]

    def test_legitimate_strings_are_not_flagged(self) -> None:
        """An earlier draft inferred boolean fields from substrings in the key
        and flagged 36 real strings across the Phase 5 documents -- a tally
        (`"0/5"`) and a sentence of prose. A check with that false-positive rate
        gets switched off, and this is what stops it coming back."""
        assert jsonio.find_stringified_scalars({
            "beats_baseline_in_folds": "0/5",
            "reason_not_tested": "334 rows is below the pre-set 400-row threshold",
            "excluded_from_design": {"is_goalkeeper": "constant in scope"},
            "note": "Pooled across folds whose base rates differ.",
        }) == []

    def test_no_module_writes_json_with_default_str(self) -> None:
        """The code rule. `default=str` is the mechanism, and the fix was to
        stop using it -- so a new module reintroducing it fails here rather
        than in a document three phases later.

        Parsed rather than grepped: three modules and this project's own
        documentation quote `json.dumps(default=str)` while explaining the
        fault, and a substring rule cannot tell an explanation from a call."""
        offenders = []
        for path in sorted((ROOT / "src").rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                target = getattr(node.func, "attr", None)
                if target not in ("dump", "dumps"):
                    continue
                for kw in node.keywords:
                    if kw.arg == "default":
                        offenders.append(
                            f"{path.relative_to(ROOT)}:{node.lineno}")
        assert offenders == [], (
            f"a `default=` hook is how np.False_ became the truthy string "
            f"'False': it fires for numpy.bool_ and never for numpy.float64, "
            f"so half the scalars take a silent path. Use src.utils.jsonio "
            f"instead. Offenders: {offenders}")


class TestGeneratedDocumentsCarryNoStringifiedVerdict:
    """The documents rule, run over what is actually on disk. The fault produced
    no exception and no wrong number -- the only place it was ever visible was
    in the finished document, so that is where this looks."""

    @staticmethod
    def _documents() -> list:
        return (sorted((ROOT / "reports").glob("*.json"))
                + sorted((ROOT / "data" / "processed").glob("_*.json"))
                + sorted((ROOT / "data" / "interim").glob("_*.json")))

    def test_every_generated_document_is_clean(self) -> None:
        documents = self._documents()
        if not documents:
            pytest.skip("no generated documents; run the pipeline first")
        findings = [f for d in documents for f in jsonio.audit_document(d)]
        assert findings == [], (
            f"{len(findings)} stringified verdict(s) in generated documents: "
            f"{[(f['document'], f['path']) for f in findings[:5]]}")

    def test_a_bare_nan_token_is_caught_even_though_it_leaves_no_string(self) -> None:
        """The other half of the numpy scalars. `numpy.float64` IS a float
        subclass, so it never reaches a `default=` hook and never becomes a
        string -- a NaN among them is written as the bare token `NaN`, which
        Python reads back and a strict reader rejects. No string, so the
        structural rules cannot see it."""
        bad = tmp_json({"x": float("nan")}, allow_nan=True)
        findings = jsonio.audit_document(bad)
        assert len(findings) == 1 and findings[0]["value"] == "NaN"

    def test_dq_022_fails_loudly_on_a_corrupted_document(self) -> None:
        """The check itself, run against a document carrying the original
        fault. Asserting that the source contains a string would test the
        spelling; this tests the behaviour, and that it BLOCKS."""
        rep = _quality_report_over({"phase5_results.json":
                                    {"trend_survives": "False"}})
        result = next(r for r in rep.results if r.id == "DQ-022")
        assert result.status == quality.FAIL
        assert result.severity == quality.ERROR
        assert result.blocking, (
            "a WARNING here would be read past, which is how the fault "
            "survived in the first place")
        assert result.evidence["findings"][0]["path"] == "$.trend_survives"

    def test_dq_022_blocks_on_a_bare_nan_token(self) -> None:
        """Confirming the Phase 6 gate response's question directly.

        A bare `NaN` is valid to Python's json.loads and invalid JSON. It parses
        in a JavaScript context too -- `JSON.parse` rejects it, but a document
        pasted into a script tag or read by a permissive parser does not -- so a
        non-finite float could reach a dashboard as a value nothing flagged.
        DQ-022 must fail the pipeline on it, not merely on stringified verdicts.
        """
        root = Path(tempfile.mkdtemp())
        (root / "results.json").write_text(
            json.dumps({"coverage": float("nan")}, allow_nan=True),
            encoding="utf-8")
        cfg_ = Config(raw={"paths": {"reports": str(root), "processed": str(root),
                                     "interim": str(root)}},
                      source_path=Path("test"))
        rep = quality.QualityReport(cfg_)
        quality.check_serialised_verdicts(cfg_, rep)
        result = next(r for r in rep.results if r.id == "DQ-022")

        assert result.status == quality.FAIL and result.blocking
        assert any(f["value"] == "NaN" for f in result.evidence["findings"]), (
            "the bare token must be named in the evidence, not just counted")

    def test_dq_022_passes_on_a_clean_document(self) -> None:
        rep = _quality_report_over({"phase5_results.json":
                                    {"trend_survives": False, "note": "0/5"}})
        result = next(r for r in rep.results if r.id == "DQ-022")
        assert result.status == quality.PASS and not result.blocking
