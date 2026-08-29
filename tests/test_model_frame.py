"""Tests against the built ``model_frame`` — the Phase 4 counterpart of the
Phase 3 panel tests.

A rule that holds on six rows of fixture data can still be wired up wrong, so
these run on the real artifact and check the properties Phase 5 is going to
rely on: no target reaches a feature, every lag points backwards, the two
position scales stay apart, and a null means what the documentation says it
means.

Skipped when the frame has not been built, so a fresh clone can still run the
suite.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.features.build_model_frame import CARRIED, OUTPUT, SUMMARY
from src.features.registry import ALL_ENTRIES, MODEL_FRAME, audit_coverage
from src.utils.config import load_config

cfg = load_config(None)
PROCESSED = cfg.path("processed")

requires_frame = pytest.mark.skipif(
    not (PROCESSED / OUTPUT).exists(),
    reason="model_frame not built -- run `python -m src.features.build_model_frame`",
)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / OUTPUT)


@pytest.fixture(scope="module")
def summary() -> dict:
    return json.loads((PROCESSED / SUMMARY).read_text(encoding="utf-8"))


def target_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns
            if c.startswith("target_") or c.startswith("transfer_target_")]


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns
            if c not in CARRIED and c not in target_columns(frame)]


@requires_frame
class TestNoTargetReachesAFeature:
    """The one guarantee the build makes, checked on the artifact."""

    def test_every_target_is_declared_a_target(self, frame) -> None:
        declared = {e.name for e in ALL_ENTRIES if e.model_usage == "target"}
        actual = {c for c in target_columns(frame) if c.startswith("target_")}
        assert actual == declared, (
            "a column named like a target that the registry does not treat as "
            "one would pass every leakage check by accident"
        )

    def test_no_target_is_declared_safe_for_the_model(self, frame) -> None:
        by_name = {e.name: e for e in ALL_ENTRIES}
        for col in target_columns(frame):
            assert not by_name[col].safe_for_model, col
            assert by_name[col].future_information_possible, col

    def test_no_feature_correlates_perfectly_with_a_target(self, frame) -> None:
        """A feature that reproduces a target exactly is the signature of a leak
        — and a rank correlation of 1.0 survives every monotone transform a
        careless derivation might have applied.
        """
        pop = frame[frame["in_population"]]
        targets = [c for c in target_columns(frame)
                   if pd.api.types.is_numeric_dtype(pop[c])]
        suspects = []
        for t in targets:
            y = pd.to_numeric(pop[t], errors="coerce")
            if y.notna().sum() < 50 or y.nunique() < 3:
                continue
            for f in feature_columns(frame):
                x = pd.to_numeric(pop[f], errors="coerce")
                both = x.notna() & y.notna()
                if both.sum() < 50 or x[both].nunique() < 3:
                    continue
                rho = x[both].corr(y[both], method="spearman")
                if pd.notna(rho) and abs(rho) > 0.999:
                    suspects.append((f, t, round(float(rho), 4)))
        assert not suspects, suspects


@requires_frame
class TestTrajectoryPointsBackwards:
    def test_prev_equals_the_players_own_previous_observed_season(self, frame) -> None:
        """Checked by reconstructing the lag independently, rather than by
        re-running the function that produced it."""
        f = frame.sort_values(["player_id", "season"])
        expected = f.groupby("player_id")["minutes_played"].shift(1)
        got = f["minutes_played_prev"]
        both = expected.notna() & got.notna()
        assert both.sum() > 1000, "too few lagged rows to be a real check"
        assert np.allclose(expected[both], got[both])

    def test_a_first_season_has_no_previous_value(self, frame) -> None:
        first = frame[frame["is_first_observed_season"].astype(bool)]
        assert len(first) > 0
        assert first["minutes_played_prev"].isna().all()
        assert first["career_minutes_to_date"].eq(0).all()

    def test_no_lagged_column_matches_a_later_season(self, frame) -> None:
        """The failure a `shift(-1)` would produce: `_prev` holding the NEXT
        season's value."""
        f = frame.sort_values(["player_id", "season"])
        following = f.groupby("player_id")["minutes_played"].shift(-1)
        both = following.notna() & f["minutes_played_prev"].notna()
        matches = np.isclose(following[both], f["minutes_played_prev"][both])
        # Some coincidental equality is possible; a systematic match is not.
        assert matches.mean() < 0.10, (
            f"{100 * matches.mean():.0f}% of lagged values equal the FOLLOWING "
            f"season -- the shift is pointing the wrong way")

    def test_peak_age_is_null_for_the_earliest_seasons(self, frame) -> None:
        earliest = frame["season"].min()
        assert frame.loc[frame["season"] == earliest,
                         "position_peak_age_estimated"].isna().all()


@requires_frame
class TestScalesStayApart:
    def test_goalkeepers_have_no_outfield_rates(self, frame) -> None:
        gk = frame[frame["is_goalkeeper"].astype(bool)]
        assert len(gk) > 100
        for col in ("xgoals_p90", "ga_total_p90", "shot_accuracy"):
            assert gk[col].isna().all(), f"{col} is populated for goalkeepers"

    def test_outfielders_have_no_goalkeeper_rates(self, frame) -> None:
        out = frame[~frame["is_goalkeeper"].astype(bool)]
        for col in ("gk_saves_p90", "gk_ga_shotstopping_p90", "gk_save_percentage"):
            assert out[col].isna().all(), f"{col} is populated for outfielders"

    def test_availability_applies_to_both(self, frame) -> None:
        """Minutes are minutes. Nulling availability for keepers would lose the
        one feature that is meaningful on both scales."""
        for is_gk in (True, False):
            block = frame[frame["is_goalkeeper"].astype(bool) == is_gk]
            assert block["minutes_share_of_available"].notna().mean() > 0.9


@requires_frame
class TestTeamAdjustedRowsAreWithheld:
    def test_multi_club_seasons_have_no_team_context(self, frame) -> None:
        """Phase 3's decision, enforced in Phase 4 rather than remembered."""
        blocked = frame[frame["exclude_from_team_adjusted"].astype(bool)]
        assert len(blocked) > 0
        for col in ("team_points_per_game", "team_possession_proxy",
                    "xg_plus_xa_share_of_team", "ga_interrupting_p90_padj"):
            assert blocked[col].isna().all(), f"{col} survived the exclusion"

    def test_single_club_outfield_rows_do_have_it(self, frame) -> None:
        ok = frame[~frame["exclude_from_team_adjusted"].astype(bool)
                   & ~frame["is_goalkeeper"].astype(bool)]
        assert ok["team_points_per_game"].notna().mean() > 0.9


@requires_frame
class TestTargetsMeanWhatTheySay:
    def test_no_target_exists_where_the_horizon_has_not_arrived(self, frame) -> None:
        """A null before the horizon is 'not yet'. Filling it would score the
        model against a future that has not happened."""
        for k in (2, 3):
            not_reached = frame[~frame[f"horizon_reached_t{k}"].astype(bool)]
            for col in [c for c in target_columns(frame) if c.endswith(f"_t{k}")]:
                assert not_reached[col].isna().all(), col

    def test_fee_magnitude_is_conditional_on_a_sale(self, frame) -> None:
        """A fee of zero and no transfer are different states; averaging them
        together would model neither."""
        for k in (2, 3):
            no_sale = frame[frame[f"target_any_fee_transfer_t{k}"] == False]  # noqa: E712
            assert len(no_sale) > 0
            assert no_sale[f"target_max_transfer_fee_eur_t{k}"].isna().all()

    def test_a_matched_player_who_never_moved_is_a_negative_not_a_null(
            self, frame) -> None:
        """The Phase 4 gate review found this one. A matched player with no rows
        in the transfers table did not transfer; his label is False. Making it
        null instead defines the target only over players who moved at some
        point, which is conditioning the label on the outcome — it dropped 37%
        of matched rows, concentrated on the group least likely to be sold, and
        inflated every positive rate and every power verdict."""
        transfers = pd.read_parquet(cfg.path("interim") / "tm_transfers.parquet")
        with_rows = set(transfers["player_id"].unique())
        eligible = frame[frame["horizon_reached_t2"].astype(bool)
                         & frame["tm_player_id"].notna()]
        never_moved = eligible[~eligible["tm_player_id"].isin(with_rows)]
        assert len(never_moved) > 100, "fixture assumption changed"
        assert never_moved["target_any_fee_transfer_t2"].notna().all()
        assert not never_moved["target_any_fee_transfer_t2"].astype(bool).any()

    def test_the_target_is_defined_for_every_matched_row_at_a_reached_horizon(
            self, frame) -> None:
        for k in (2, 3):
            eligible = frame[frame[f"horizon_reached_t{k}"].astype(bool)
                             & frame["tm_player_id"].notna()]
            assert eligible[f"target_any_fee_transfer_t{k}"].notna().all()

    def test_the_target_is_undefined_for_an_unmatched_player(self, frame) -> None:
        """An unmatched player cannot be observed moving. That is genuinely no
        observation, and it must stay null rather than becoming a negative."""
        unmatched = frame[frame["tm_player_id"].isna()]
        assert len(unmatched) > 0
        assert unmatched["target_any_fee_transfer_t2"].isna().all()

    def test_significant_is_a_subset_of_any_fee(self, frame) -> None:
        for k in (2, 3):
            sig = frame[f"target_significant_transfer_t{k}"]
            any_fee = frame[f"target_any_fee_transfer_t{k}"]
            both = sig.notna() & any_fee.notna()
            assert not (sig[both].astype(bool) & ~any_fee[both].astype(bool)).any()

    def test_significant_threshold_matches_the_configured_one(self, frame) -> None:
        threshold = float(cfg.require("targets", "significant_transfer_threshold_eur"))
        for k in (2, 3):
            sig = frame[f"target_significant_transfer_t{k}"]
            fee = frame[f"target_max_transfer_fee_eur_t{k}"]
            known = sig.notna() & fee.notna()
            assert (sig[known].astype(bool) == (fee[known] >= threshold)).all()

    def test_a_doubling_flag_is_measured_against_the_prediction_date_value(
            self, frame) -> None:
        """Not against the season-T value: the prediction-date figure is the one
        the model is given, so the target must share its baseline."""
        pop = frame[frame["target_comp_doubled_t2"].notna()]
        base = pd.to_numeric(pop["guaranteed_compensation"], errors="coerce")
        implied = np.expm1(pop["target_log_comp_t2"])
        multiple = float(cfg.require("targets", "breakout_multiple"))
        expected = implied >= multiple * base
        assert (expected == pop["target_comp_doubled_t2"].astype(bool)).all()

    def test_built_targets_agree_with_the_panels_observability_flags(
            self, frame) -> None:
        """Two independent code paths, one answer.

        Phase 3's panel decided whether an outcome COULD be observed, without
        building it. Phase 4 built it. They share no code, so exact agreement is
        evidence rather than tautology — and a disagreement would mean one of
        them is wrong about what the snapshot contains.
        """
        for k in (2, 3):
            reached = frame[frame[f"horizon_reached_t{k}"].astype(bool)]
            for flag, target in ((f"comp_target_observable_t{k}", f"target_log_comp_t{k}"),
                                 (f"mv_target_observable_t{k}", f"target_log_mv_t{k}")):
                observable = reached[flag].fillna(False).astype(bool)
                built = reached[target].notna()
                assert (observable == built).all(), {
                    "flag": flag,
                    "observable_but_not_built": int((observable & ~built).sum()),
                    "built_but_not_observable": int((~observable & built).sum()),
                }

    def test_monetary_targets_are_on_a_log_scale_and_positive(self, frame) -> None:
        """A log1p target that comes out negative means a negative amount of
        money reached it."""
        for col in ("target_log_comp_t2", "target_log_comp_t3",
                    "target_log_mv_t2", "target_log_mv_t3"):
            values = frame[col].dropna()
            assert len(values) > 100
            assert (values > 0).all(), col

    def test_targets_are_never_imputed(self, frame) -> None:
        """Every target has real missingness. A fully populated one would mean
        somebody filled it in."""
        reached = frame[frame["horizon_reached_t2"].astype(bool)
                        & frame["in_population"]]
        for col in [c for c in target_columns(frame) if c.endswith("_t2")]:
            assert reached[col].isna().any(), (
                f"{col} has no missing values where the horizon has arrived -- "
                f"target missingness is an outcome, not a gap to fill")


@requires_frame
class TestNoExactDuplicateFeatures:
    """Two different rules, because two different things are true.

    The panel may legitimately carry two columns that correlate at 1.000 —
    `age_at_prediction_date` and `age_at_league_year_end` differ by about a
    month and the U22 rule needs the League Year one specifically. What must not
    happen is either of them reaching a MODEL together, and that is Phase 5's
    job (`design._duplicate_columns`), tested in `test_models.py`.

    What Phase 4 must not do is *create* a column that restates another. That is
    what `available_minutes` was, and it was removed.
    """

    def test_no_engineered_feature_restates_another_exactly(self, frame, summary) -> None:
        carried = set(CARRIED)
        exact = [p for p in summary["near_duplicate_feature_pairs"]
                 if abs(p["pearson_r"]) >= 0.9999
                 and not (p["a"] in carried and p["b"] in carried)]
        assert not exact, (
            "an engineered column duplicates another exactly; remove it rather "
            "than documenting it", exact)

    def test_the_scan_covers_carried_columns_too(self, summary) -> None:
        """The first version scanned only the columns this module created, so
        `age_at_prediction_date` ~ `age_at_league_year_end` at r = 1.000 was
        never noticed — both are carried, so neither was compared with the
        other. It surfaced in Phase 5 as a variance inflation factor of 1.5e15.
        """
        carried = set(CARRIED)
        pairs = summary["near_duplicate_feature_pairs"]
        assert any(p["a"] in carried and p["b"] in carried for p in pairs), (
            "the scan is not reaching the carried columns")

    def test_the_known_near_duplicates_are_still_the_known_ones(self, summary) -> None:
        """A NEW pair appearing unnoticed is how brief §19's audit gets skipped.
        These are the ones that have been looked at and explained."""
        found = {tuple(sorted((p["a"], p["b"])))
                 for p in summary["near_duplicate_feature_pairs"]}
        expected = {
            # Carried, and legitimately both in the panel. Phase 5's design
            # matrix keeps only one of each.
            ("age_at_league_year_end", "age_at_prediction_date"),
            ("multi_club_season", "n_teams"),
            ("exclude_from_team_adjusted", "n_teams"),
            ("exclude_from_team_adjusted", "multi_club_season"),
            ("salary_season", "season"),
            ("age_at_prediction_date", "age_squared"),
            ("age_at_league_year_end", "age_squared"),
            ("base_salary", "guaranteed_compensation"),
            ("minutes_played", "minutes_share_of_available"),
            ("salary_is_for_feature_season", "salary_season_lag"),
            # Engineered, and explained in METHODOLOGY §12.4.
            ("ga_interrupting_p90", "ga_interrupting_p90_padj"),
            ("minutes_played_trailing_3y_mean",
             "minutes_share_of_available_trailing_3y_mean"),
            ("minutes_played_prev", "minutes_share_of_available_prev"),
        }
        assert found == expected, {"new": found - expected, "gone": expected - found}


@requires_frame
class TestRegistryCoversTheModelFrame:
    def test_every_column_is_declared(self) -> None:
        coverage = audit_coverage(cfg)
        mf = coverage["tables"][MODEL_FRAME]
        assert mf["present"]
        assert mf["undeclared_columns"] == [], mf["undeclared_columns"]
        assert mf["declared_but_absent"] == [], mf["declared_but_absent"]

    def test_carried_columns_are_not_redeclared(self, frame) -> None:
        """One column, one declaration. Two declarations are two things that can
        disagree, and the disagreement would be invisible."""
        owned = [e.name for e in ALL_ENTRIES if e.table == MODEL_FRAME]
        assert not set(owned) & set(CARRIED)
        assert len(owned) == len(set(owned)), "a model-frame column declared twice"

    def test_the_league_strength_decision_is_recorded(self, summary) -> None:
        """Phase 3 found the adjustment infeasible. Its absence must be a
        recorded decision, not a gap someone later fills with a guess."""
        assert summary["league_strength_adjustment"] == "none"
