"""Integration checks against the built artifacts.

These assert properties of the real pipeline output rather than of fixtures, so
they catch a regression that unit tests on pure functions cannot: a grain that
collapsed, a leaky column that reappeared, a quarantine that stopped working.

Skipped cleanly when the pipeline has not been run, so a fresh clone still has
a green suite.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.utils.config import load_config

cfg = load_config()
ROOT = Path(__file__).resolve().parents[1]
INTERIM = cfg.path("interim")
PROCESSED = cfg.path("processed")

requires_interim = pytest.mark.skipif(
    not (INTERIM / "asa_player_xgoals.parquet").exists(),
    reason="interim tables not built -- run python -m src.data.build_interim",
)
requires_identity = pytest.mark.skipif(
    not (PROCESSED / "player_identity_map.parquet").exists(),
    reason="identity map not built -- run python -m src.data.identity",
)


@requires_interim
class TestGrain:
    def test_performance_grain_is_player_season(self) -> None:
        xg = pd.read_parquet(INTERIM / "asa_player_xgoals.parquet")
        assert not xg.duplicated(subset=["player_id", "season"]).any()

    def test_salary_keeps_release_level_grain(self) -> None:
        """Collapsing to one row per player-season would discard the
        publication date and make point-in-time joins impossible."""
        sal = pd.read_parquet(INTERIM / "asa_player_salaries.parquet")
        assert "mlspa_release" in sal.columns
        per_season = sal.groupby(["player_id", "season"]).size()
        assert (per_season > 1).any(), "expected multiple MLSPA releases per season"

    def test_valuations_keep_date_level_grain(self) -> None:
        path = INTERIM / "tm_player_valuations.parquet"
        if not path.exists():
            pytest.skip("overlay disabled")
        pv = pd.read_parquet(path)
        assert "date" in pv.columns
        assert not pv.duplicated(subset=["player_id", "date"]).any()


@requires_interim
class TestLeakageControls:
    def test_asa_career_season_list_dropped(self) -> None:
        """season_name enumerates a player's whole career, including seasons
        after any historical prediction date."""
        players = pd.read_parquet(INTERIM / "asa_players.parquet")
        assert "season_name" not in players.columns

    @pytest.mark.parametrize("banned", [
        "market_value_in_eur", "highest_market_value_in_eur",
        "contract_expiration_date", "international_caps",
        "current_club_id", "last_season",
    ])
    def test_transfermarkt_snapshot_fields_absent(self, banned: str) -> None:
        path = INTERIM / "tm_players.parquet"
        if not path.exists():
            pytest.skip("overlay disabled")
        assert banned not in pd.read_parquet(path).columns

    def test_no_record_dated_after_snapshot(self) -> None:
        as_of = pd.Timestamp(cfg.as_of_date)
        sal = pd.read_parquet(INTERIM / "asa_player_salaries.parquet")
        assert (sal["mlspa_release"] <= as_of).all()

        tr_path = INTERIM / "tm_transfers.parquet"
        if tr_path.exists():
            tr = pd.read_parquet(tr_path)
            assert (tr["transfer_date"].dropna() <= as_of).all()

    def test_future_dated_transfers_quarantined_not_deleted(self) -> None:
        path = INTERIM / "tm_transfers_quarantined.parquet"
        if not path.exists():
            pytest.skip("overlay disabled")
        q = pd.read_parquet(path)
        assert len(q) > 0, "known placeholder rows should have been quarantined"
        assert (q["transfer_date"] > pd.Timestamp(cfg.as_of_date)).all()
        assert "quarantine_reason" in q.columns

    def test_every_quarantined_row_has_a_named_reason(self) -> None:
        """Exclusions must be named and counted, never silent."""
        path = INTERIM / "tm_transfers_quarantined.parquet"
        if not path.exists():
            pytest.skip("overlay disabled")
        q = pd.read_parquet(path)
        assert q["quarantine_reason"].notna().all()
        assert (q["quarantine_reason"].astype(str).str.len() > 0).all()
        assert set(q["quarantine_reason"].unique()) <= {
            "future_dated_contract_end_placeholder", "future_dated_other"}

    def test_no_date_column_in_any_table_exceeds_as_of(self) -> None:
        """Exhaustive sweep, mirroring DQ-020: a new table or a new date column
        is covered without anyone remembering to add a case here."""
        as_of = pd.Timestamp(cfg.as_of_date)
        checked = 0
        for path in sorted(INTERIM.glob("*.parquet")):
            if path.stem.endswith("_quarantined"):
                continue
            df = pd.read_parquet(path)
            for col in df.columns:
                if pd.api.types.is_datetime64_any_dtype(df[col]):
                    checked += 1
                    assert not (df[col] > as_of).any(), f"{path.stem}.{col} holds future dates"
        assert checked > 0, "expected at least one date column to sweep"

    def test_window_boundary_transfers_retained_not_dropped(self) -> None:
        """01-01, 06-30 and 12-31 are real transfer-window boundaries that
        Transfermarkt rounds to. Many carry genuine fees, so the pattern is
        flagged as imprecise dating, never excluded."""
        path = INTERIM / "tm_transfers.parquet"
        if not path.exists():
            pytest.skip("overlay disabled")
        tr = pd.read_parquet(path)
        assert "date_precision" in tr.columns
        boundary = tr[tr["date_precision"] == "window_boundary"]
        assert len(boundary) > 1000, "window-boundary rows must be retained"
        assert (boundary["transfer_fee"] > 0).sum() > 0, (
            "genuine fee-bearing transfers sit on these dates -- excluding the "
            "pattern wholesale would discard real data"
        )
        assert set(tr["date_precision"].unique()) <= {"day", "window_boundary"}


@requires_identity
class TestIdentityMap:
    def test_unmatched_players_are_retained(self) -> None:
        """Gate condition D: the unmatched are evidence, never dropped."""
        idmap = pd.read_parquet(PROCESSED / "player_identity_map.parquet")
        tm = idmap[idmap["source"] == "transfermarkt"]
        unmatched = tm[tm["source_player_id"].isna()]
        assert len(unmatched) > 0
        assert (unmatched["no_match_reason"] != "").all(), "every non-match needs a reason"

    def test_every_asa_player_has_a_row(self) -> None:
        idmap = pd.read_parquet(PROCESSED / "player_identity_map.parquet")
        players = pd.read_parquet(INTERIM / "asa_players.parquet")
        asa_rows = idmap[idmap["source"] == "asa"]
        assert set(asa_rows["canonical_player_id"]) == set(players["player_id"])

    def test_only_exact_or_adjudicated_matches_bypass_review(self) -> None:
        """A row may skip review for exactly two reasons: it is an exact
        name + DOB agreement, or a human has already reviewed it. Anything else
        clearing the flag would mean an uncertain identity was silently merged.
        """
        idmap = pd.read_parquet(PROCESSED / "player_identity_map.parquet")
        tm = idmap[idmap["source"] == "transfermarkt"]
        no_review = tm[~tm["manual_review_flag"] & tm["source_player_id"].notna()]

        adj_path = cfg.path("external") / "identity_review_adjudications.csv"
        adjudicated = set()
        if adj_path.exists():
            adjudicated = set(pd.read_csv(adj_path)["canonical_player_id"])

        unexplained = no_review[
            (no_review["matching_method"] != "exact_name_dob")
            & ~no_review["canonical_player_id"].isin(adjudicated)
        ]
        assert unexplained.empty, unexplained[
            ["canonical_player_id", "matching_method"]].to_dict("records")

    def test_rejected_matches_are_demoted_not_left_in_place(self) -> None:
        """A reviewer judging two records to be different people must change the
        artifact, not just a report."""
        adj_path = cfg.path("external") / "identity_review_adjudications.csv"
        if not adj_path.exists():
            pytest.skip("no adjudications recorded")
        adj = pd.read_csv(adj_path)
        rejected = set(adj.loc[adj["verdict"] == "incorrect", "canonical_player_id"])
        if not rejected:
            pytest.skip("no rejections recorded")
        idmap = pd.read_parquet(PROCESSED / "player_identity_map.parquet")
        tm = idmap[(idmap["source"] == "transfermarkt")
                   & idmap["canonical_player_id"].isin(rejected)]
        assert tm["source_player_id"].isna().all()
        assert (tm["no_match_reason"] == "manual_review_rejected").all()

    def test_only_accepted_tiers_or_a_human_verdict_produce_a_join_key(self) -> None:
        """The Phase 4 accept policy, checked on the artifact rather than the code.

        A tier outside `auto_accept_methods` may propose a candidate, but only a
        reviewer can turn one into a `source_player_id`. If this ever fails, a
        75%-wrong tier is silently in the market-value join.
        """
        idmap = pd.read_parquet(PROCESSED / "player_identity_map.parquet")
        accept = set(cfg.require("entity_resolution", "auto_accept_methods"))
        matched = idmap[(idmap["source"] == "transfermarkt")
                        & idmap["source_player_id"].notna()]

        auto = matched[matched["accepted_via"] == "auto_tier"]
        assert set(auto["matching_method"]) <= accept, (
            f"merged without a human verdict from a tier outside the policy: "
            f"{sorted(set(auto['matching_method']) - accept)}"
        )
        assert set(matched["accepted_via"]) <= {"auto_tier", "manual_review"}

        promoted = matched[matched["accepted_via"] == "manual_review"]
        adj_path = cfg.path("external") / "identity_review_adjudications.csv"
        confirmed = set()
        if adj_path.exists():
            adj = pd.read_csv(adj_path)
            confirmed = set(adj.loc[adj["verdict"] == "correct", "canonical_player_id"])
        assert set(promoted["canonical_player_id"]) <= confirmed, (
            "a row was promoted without a `correct` verdict behind it"
        )

    def test_a_proposal_is_never_a_join_key(self) -> None:
        """`proposed_*` exists so a withheld candidate stays reviewable. It must
        never be reachable by a join, and it must never sit alongside a match."""
        idmap = pd.read_parquet(PROCESSED / "player_identity_map.parquet")
        tm = idmap[idmap["source"] == "transfermarkt"]
        both = tm[tm["source_player_id"].notna() & tm["proposed_source_player_id"].notna()]
        assert both.empty, "a row cannot be both matched and awaiting a decision"

        proposals = tm[tm["proposed_source_player_id"].notna()]
        assert (proposals["no_match_reason"] == "tier_not_auto_accepted").all()
        assert proposals["manual_review_flag"].all(), (
            "a withheld candidate that is not in the review queue is just a dropped one"
        )

    def test_the_weak_tiers_contribute_nothing_unreviewed(self) -> None:
        """Measured at 75% and 100% wrong. Nothing from them may reach the panel
        on the matcher's say-so alone."""
        idmap = pd.read_parquet(PROCESSED / "player_identity_map.parquet")
        weak = idmap[(idmap["source"] == "transfermarkt")
                     & idmap["matching_method"].isin(
                         ["fuzzy_name_dob", "name_only_unique", "given_name_only_dob"])
                     & idmap["source_player_id"].notna()]
        assert (weak["accepted_via"] == "manual_review").all(), weak[
            ["canonical_player_id", "matching_method", "accepted_via"]].to_dict("records")

    def test_no_canonical_id_maps_to_two_source_ids(self) -> None:
        idmap = pd.read_parquet(PROCESSED / "player_identity_map.parquet")
        tm = idmap[(idmap["source"] == "transfermarkt") & idmap["source_player_id"].notna()]
        assert not tm.duplicated(subset=["canonical_player_id"]).any()

    def test_known_absent_players_do_not_match(self) -> None:
        """Regression fixture: these have live transfermarkt.com pages but are
        absent from the CC0 redistribution. A match means coverage changed."""
        import json
        summary = json.loads(
            (PROCESSED / "_identity_summary.json").read_text(encoding="utf-8"))
        if not summary.get("overlay_enabled"):
            pytest.skip("overlay disabled")
        for f in summary["known_absent_fixture"]:
            assert f["passed"], f"{f['name']}: expected no_match, observed {f['observed']}"


requires_panel = pytest.mark.skipif(
    not (PROCESSED / "prediction_points.parquet").exists(),
    reason="panel not built -- run python -m src.features.panel",
)


@requires_panel
class TestPredictionPointsLeakage:
    """The brief's critical test (section 42), asserted on the real panel.

    "Verify that a feature from season T+1 cannot enter the training features
    for a prediction made at T." Every monetary observation in the panel is
    joined as-of, so the property reduces to: no carried observation is dated
    after its own row's prediction date.
    """

    @staticmethod
    def _panel() -> pd.DataFrame:
        return pd.read_parquet(PROCESSED / "prediction_points.parquet")

    def test_prediction_date_is_first_february_after_the_season(self) -> None:
        p = self._panel()
        assert (p["prediction_date"].dt.year == p["season"] + 1).all()
        assert (p["prediction_date"].dt.month == 2).all()
        assert (p["prediction_date"].dt.day == 1).all()

    def test_no_salary_observation_postdates_its_prediction_date(self) -> None:
        p = self._panel()
        late = p[p["salary_observed_at"] > p["prediction_date"]]
        assert late.empty, f"{len(late)} rows carry a future salary release"

    def test_no_valuation_postdates_its_prediction_date(self) -> None:
        p = self._panel()
        late = p[p["mv_observed_at"] > p["prediction_date"]]
        assert late.empty, f"{len(late)} rows carry a future valuation"

    def test_compensation_never_describes_a_later_season(self) -> None:
        """A season-T+1 salary reaching a season-T row is the exact failure the
        event-grained salary table exists to prevent."""
        p = self._panel()
        assert not (p["salary_season"] > p["season"]).any()

    def test_staleness_is_never_negative(self) -> None:
        """A negative staleness would mean an observation from the future was
        used, which the two tests above should already have caught -- this
        catches it arithmetically as well, in case a join changes shape."""
        p = self._panel()
        for col in ("salary_staleness_days", "mv_staleness_days"):
            assert not (p[col] < 0).any(), col

    def test_grain_is_player_season(self) -> None:
        p = self._panel()
        assert not p.duplicated(subset=["player_id", "season"]).any()

    def test_population_frame_is_not_conditioned_on_transfermarkt(self) -> None:
        """Gate condition: the frame comes from ASA. Unmatched players must be
        present in the panel, carrying tm_matched as an observed covariate."""
        p = self._panel()
        assert (~p["tm_matched"]).sum() > 0, (
            "an all-matched panel means the frame was filtered on match success"
        )

    def test_multi_club_seasons_kept_and_excluded_from_team_adjustment(self) -> None:
        """Phase 3 decision: carry the indicator, exclude those rows from
        team-adjusted features, do not drop them and do not minutes-weight
        across clubs."""
        p = self._panel()
        multi = p[p["multi_club_season"].astype(bool)]
        assert len(multi) > 0, "multi-club seasons must remain in the panel"
        assert multi["team_id"].isna().all(), (
            "a pooled multi-club season must not carry a single-club attribution"
        )
        assert multi["exclude_from_team_adjusted"].all()

    def test_roster_proxies_carry_the_estimated_suffix(self) -> None:
        """Brief section 45: estimated quantities must never read as observed."""
        p = self._panel()
        for col in ("comp_above_max_budget_charge_estimated", "u22_slot_eligible_estimated"):
            assert col in p.columns
        assert not {"is_designated_player", "dp_status", "u22_status"} & set(p.columns)

    def test_u22_flag_is_null_before_the_initiative_existed(self) -> None:
        p = self._panel()
        first = int(cfg.require("roster_rules", "u22_initiative", "first_season"))
        before = p[p["season"] < first]
        assert before["u22_slot_eligible_estimated"].isna().all()

    def test_budget_charge_flag_recovers_hand_checked_designated_players(self) -> None:
        import json
        s = json.loads((PROCESSED / "_panel_summary.json").read_text(encoding="utf-8"))
        hs = s["roster_status"]["above_max_budget_charge"]
        assert hs["known_dp_found_in_panel"] >= 15
        assert hs["known_dp_recall"] == 1.0, [
            c for c in hs["known_dp_checks"] if not c["passed"]
        ]


class TestTheTwoConfigsStayInStep:
    """`config.overlay_off.yaml` is a full copy of `config.yaml` with one flag
    flipped, and nothing about that arrangement makes a one-sided edit fail.

    It had already happened once. The `evaluation.product` block was added to
    the primary config when the Phase 7 gate conditions were pre-registered and
    never to the copy, so the ASA-only tier's product layer was broken from that
    commit until the final cleanup ran it end to end. A missing config key is a
    loud failure; a missing config key in the file that nothing routinely
    exercises is a silent one.

    This does not fix the duplication. It makes the divergence fail here instead
    of three phases later.
    """

    @staticmethod
    def _load(name: str) -> dict:
        import yaml
        return yaml.safe_load(
            (ROOT / "config" / name).read_text(encoding="utf-8"))

    def test_the_only_difference_is_the_overlay_flag(self) -> None:
        primary = self._load("config.yaml")
        overlay_off = self._load("config.overlay_off.yaml")

        assert (primary["sources"]["transfermarkt"]["enable_market_value_overlay"]
                is True)
        assert (overlay_off["sources"]["transfermarkt"]["enable_market_value_overlay"]
                is False)

        # Neutralise the one intended difference, then require exact equality.
        overlay_off["sources"]["transfermarkt"]["enable_market_value_overlay"] = True
        differing = sorted(k for k in set(primary) | set(overlay_off)
                           if primary.get(k) != overlay_off.get(k))
        assert differing == [], (
            f"the two configs diverge beyond the overlay flag, in {differing}. "
            f"A key added to one and not the other makes the ASA-only tier "
            f"verify a different configuration than the one being tested.")
