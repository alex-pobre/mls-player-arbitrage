"""Acquire raw American Soccer Analysis data into ``data/raw/asa/``.

Season-scoped endpoints are fetched one season per request; see
``asa_client`` for why that is mandatory rather than merely tidy.

Usage:
    python -m src.data.acquire_asa [--force] [--seasons 2015 2016 ...]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

from src.data.asa_client import ASAClient
from src.utils.config import Config, load_config
from src.utils.logging import get_logger

log = get_logger(__name__)


def acquire(cfg: Config, seasons: list[int] | None = None, force: bool = False) -> dict:
    """Download every configured ASA endpoint. Returns a provenance manifest."""
    client = ASAClient(cfg)
    seasons = seasons or cfg.seasons
    endpoints: dict[str, dict] = cfg.require("sources", "asa", "endpoints")

    manifest: dict = {
        "source": "american_soccer_analysis",
        "base_url": client.base_url,
        "league": client.league,
        "downloaded_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "as_of_date": str(cfg.as_of_date),
        "seasons": seasons,
        "endpoints": {},
    }

    for table, spec in endpoints.items():
        path = spec["path"]
        if spec.get("season_scoped", False):
            by_season = client.fetch_seasons(path, seasons, force=force)
            manifest["endpoints"][table] = {
                "path": path,
                "season_scoped": True,
                "rows_by_season": {str(s): len(r) for s, r in by_season.items()},
                "rows_total": sum(len(r) for r in by_season.values()),
            }
        else:
            rows = client.fetch(path, force=force)
            manifest["endpoints"][table] = {
                "path": path,
                "season_scoped": False,
                "rows_total": len(rows),
            }
        log.info("acquired %-24s %8d rows",
                 table, manifest["endpoints"][table]["rows_total"])

    manifest_path = cfg.path("raw") / "asa" / "_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("manifest written: %s", manifest_path)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true",
                    help="re-download even if a cached response exists")
    ap.add_argument("--seasons", nargs="*", type=int, default=None)
    a = ap.parse_args()

    cfg = load_config(a.config)
    m = acquire(cfg, seasons=a.seasons, force=a.force)
    total = sum(e["rows_total"] for e in m["endpoints"].values())
    log.info("done: %d endpoints, %d rows total", len(m["endpoints"]), total)


if __name__ == "__main__":
    main()
