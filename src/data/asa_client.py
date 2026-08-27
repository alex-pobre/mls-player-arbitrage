"""Client for the American Soccer Analysis public API.

The one thing this module exists to prevent
--------------------------------------------
ASA hard-caps any single response at exactly 10,000 rows and truncates
**silently** -- no error, no pagination cursor, no warning. Verified 2026-08-26:
an unfiltered ``/mls/players/salaries`` call reports 901 rows for the 2013
season, while a season-scoped call for 2013 alone returns 1,697. A pipeline
built on unscoped calls would train on quietly incomplete data and never know.

Every collection endpoint is therefore queried season-by-season, and every
response is checked against the cap. Hitting it raises rather than returning
partial data.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests

from src.utils.config import Config
from src.utils.logging import get_logger

log = get_logger(__name__)


class ResponseTruncatedError(RuntimeError):
    """A response reached the row cap, so it is presumed silently truncated."""


class ASAClient:
    """Rate-limited, retrying, truncation-checked ASA API client.

    Responses are cached on disk under ``data/raw/asa`` and reused unless
    ``force`` is set, so reruns cost nothing and the raw layer stays a faithful
    record of what the source returned.
    """

    def __init__(self, cfg: Config, cache_dir: Path | None = None) -> None:
        self.cfg = cfg
        self.base_url = str(cfg.require("sources", "asa", "base_url")).rstrip("/")
        self.league = str(cfg.require("sources", "asa", "league"))
        self.row_cap = int(cfg.require("sources", "asa", "response_row_cap"))
        self.timeout = int(cfg.require("sources", "asa", "request_timeout_s"))
        self.sleep_s = float(cfg.require("sources", "asa", "rate_limit_sleep_s"))
        self.max_retries = int(cfg.require("sources", "asa", "max_retries"))
        self.backoff_base = float(cfg.require("sources", "asa", "backoff_base_s"))
        self.cache_dir = cache_dir or (cfg.path("raw") / "asa")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": str(cfg.require("sources", "asa", "user_agent"))}
        )
        self._last_request_at = 0.0

    # -- internals --------------------------------------------------------

    def _throttle(self) -> None:
        """Space requests out. ASA rate-limits; we stay well inside it."""
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.sleep_s:
            time.sleep(self.sleep_s - elapsed)
        self._last_request_at = time.monotonic()

    def _request(self, url: str, params: dict[str, Any]) -> list[dict]:
        """GET with retry and exponential backoff on transient failures."""
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            if attempt:
                delay = self.backoff_base ** attempt
                log.warning("retry %d/%d in %.1fs -- %s",
                            attempt, self.max_retries - 1, delay, last_error)
                time.sleep(delay)
            self._throttle()
            try:
                r = self.session.get(url, params=params, timeout=self.timeout)
                # 429 and 5xx are transient; 4xx otherwise is a real error.
                if r.status_code == 429 or r.status_code >= 500:
                    last_error = RuntimeError(f"HTTP {r.status_code}")
                    continue
                r.raise_for_status()
                payload = r.json()
            except (requests.RequestException, json.JSONDecodeError) as exc:
                last_error = exc
                continue
            if not isinstance(payload, list):
                raise TypeError(
                    f"expected a JSON array from {url}, got {type(payload).__name__}"
                )
            return payload
        raise RuntimeError(f"giving up on {url} after {self.max_retries} attempts: {last_error}")

    def _check_not_truncated(self, rows: list[dict], label: str) -> None:
        """Reject any response sitting exactly on the cap.

        Landing on the cap exactly is overwhelmingly more likely to be
        truncation than a coincidence, and the cost of a false positive (an
        explicit failure) is far lower than the cost of a false negative
        (silent data loss).
        """
        if len(rows) >= self.row_cap:
            raise ResponseTruncatedError(
                f"{label} returned {len(rows)} rows, at or above the "
                f"{self.row_cap}-row API cap -- the response is presumed "
                f"silently truncated. Query a narrower slice (season-scoped)."
            )

    # -- public API -------------------------------------------------------

    def fetch(
        self,
        path: str,
        season: int | None = None,
        force: bool = False,
    ) -> list[dict]:
        """Fetch one endpoint, optionally scoped to a season.

        Results are cached under ``data/raw/asa/<endpoint>[__<season>].json``.
        """
        slug = path.strip("/").replace("/", "__")
        name = f"{slug}__{season}.json" if season is not None else f"{slug}.json"
        cache_file = self.cache_dir / name

        if cache_file.exists() and not force:
            rows = json.loads(cache_file.read_text(encoding="utf-8"))
            self._check_not_truncated(rows, f"{name} (cached)")
            return rows

        url = f"{self.base_url}/{self.league}/{path.strip('/')}"
        params: dict[str, Any] = {}
        if season is not None:
            params["season_name"] = season

        rows = self._request(url, params)
        self._check_not_truncated(rows, name)

        cache_file.write_text(
            json.dumps(rows, ensure_ascii=False), encoding="utf-8"
        )
        log.info("fetched %-42s %6d rows", name, len(rows))
        return rows

    def fetch_seasons(
        self,
        path: str,
        seasons: list[int],
        force: bool = False,
    ) -> dict[int, list[dict]]:
        """Fetch a season-scoped endpoint across seasons, one request each.

        This is the only correct way to read a collection endpoint -- see the
        module docstring.
        """
        return {s: self.fetch(path, season=s, force=force) for s in seasons}
