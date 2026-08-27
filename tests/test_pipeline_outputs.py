"""Integration checks against the built artifacts.

These assert properties of the real pipeline output rather than of fixtures, so
they catch a regression that unit tests on pure functions cannot: a grain that
collapsed, a leaky column that reappeared, a quarantine that stopped working.

Skipped cleanly when the pipeline has not been run, so a fresh clone still has
a green suite.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.utils.config import load_config

cfg = load_config()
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

    def test_only_exact_matches_bypass_review(self) -> None:
        idmap = pd.read_parquet(PROCESSED / "player_identity_map.parquet")
        tm = idmap[idmap["source"] == "transfermarkt"]
        no_review = tm[~tm["manual_review_flag"]]
        assert set(no_review["matching_method"]) <= {"exact_name_dob"}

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
