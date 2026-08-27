"""Tests for the ASA client, focused on the silent-truncation guard.

This is the highest-value test in Phase 2. ASA caps any response at exactly
10,000 rows and truncates without an error, a warning or a pagination cursor.
A pipeline that reads unscoped endpoints would train on quietly incomplete data
and never find out. These tests make sure the guard cannot be removed silently.
"""

from __future__ import annotations

import json

import pytest

from src.data.asa_client import ASAClient, ResponseTruncatedError
from src.utils.config import Config


def make_config(tmp_path, row_cap: int = 10) -> Config:
    return Config(
        raw={
            "paths": {"raw": "raw", "interim": "interim", "processed": "processed",
                      "external": "external", "reports": "reports"},
            "project": {"as_of_date": "2026-08-26"},
            "seasons": {"first": 2020, "last": 2022, "in_progress": [2022]},
            "sources": {
                "asa": {
                    "base_url": "https://example.invalid/api/v1",
                    "league": "mls",
                    "response_row_cap": row_cap,
                    "request_timeout_s": 5,
                    "rate_limit_sleep_s": 0.0,
                    "max_retries": 2,
                    "backoff_base_s": 1.0,
                    "user_agent": "test",
                },
                "transfermarkt": {"enable_market_value_overlay": True},
            },
        },
        source_path=tmp_path / "config.yaml",
    )


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr("src.utils.config.project_root", lambda: tmp_path)
    cfg = make_config(tmp_path)
    return ASAClient(cfg, cache_dir=tmp_path / "asa")


class TestTruncationGuard:
    def test_response_at_cap_raises(self, client) -> None:
        """A response sitting exactly on the cap is presumed truncated."""
        rows = [{"player_id": str(i)} for i in range(client.row_cap)]
        with pytest.raises(ResponseTruncatedError, match="presumed"):
            client._check_not_truncated(rows, "players/xgoals")

    def test_response_above_cap_raises(self, client) -> None:
        rows = [{"player_id": str(i)} for i in range(client.row_cap + 5)]
        with pytest.raises(ResponseTruncatedError):
            client._check_not_truncated(rows, "players/xgoals")

    def test_response_below_cap_passes(self, client) -> None:
        rows = [{"player_id": str(i)} for i in range(client.row_cap - 1)]
        client._check_not_truncated(rows, "players/xgoals")  # must not raise

    def test_empty_response_passes(self, client) -> None:
        """2011 and 2012 legitimately return zero rows; that is not truncation."""
        client._check_not_truncated([], "players/xgoals__2011")

    def test_guard_also_applies_to_cached_responses(self, client) -> None:
        """A truncated response already on disk must not slip through on rerun."""
        cache = client.cache_dir / "players__xgoals__2021.json"
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps([{"player_id": str(i)} for i in range(client.row_cap)]),
            encoding="utf-8",
        )
        with pytest.raises(ResponseTruncatedError):
            client.fetch("players/xgoals", season=2021)


class TestFetchBehaviour:
    def test_cache_is_reused_without_network(self, client) -> None:
        cache = client.cache_dir / "players__xgoals__2021.json"
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([{"player_id": "abc"}]), encoding="utf-8")

        def explode(*a, **k):  # pragma: no cover -- must never be called
            raise AssertionError("network was used despite a warm cache")

        client._request = explode
        assert client.fetch("players/xgoals", season=2021) == [{"player_id": "abc"}]

    def test_fetch_seasons_issues_one_request_per_season(self, client) -> None:
        seen: list[int | None] = []

        def fake_request(url, params):
            seen.append(params.get("season_name"))
            return [{"player_id": "x"}]

        client._request = fake_request
        out = client.fetch_seasons("players/xgoals", [2020, 2021, 2022])

        assert seen == [2020, 2021, 2022], "each season must be its own request"
        assert set(out) == {2020, 2021, 2022}

    def test_non_list_payload_rejected(self, client) -> None:
        client.session.get = lambda *a, **k: _FakeResponse({"error": "nope"})
        with pytest.raises(TypeError, match="JSON array"):
            client.fetch("players/xgoals", season=2021)


class _FakeResponse:
    def __init__(self, payload, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self) -> None:
        return None
