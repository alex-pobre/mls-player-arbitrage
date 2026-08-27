"""Acquire the Transfermarkt CC0 redistribution into ``data/raw/transfermarkt/``.

LICENSING -- read before modifying this module
----------------------------------------------
transfermarkt.com's terms of use section 11.1 prohibits automated access
("bots, spiders, screen scraping") **and** use of its content "for the training
or development of artificial intelligence".

This project therefore **never** contacts transfermarkt.com. It downloads only
the third-party CC0-licensed redistribution published by
``dcaribou/transfermarkt-datasets``. A CC0 declaration made by a redistributor
may not resolve restrictions attaching to the upstream source; that unresolved
conflict is documented openly in DATA_SOURCES.md section 4 rather than glossed.

If the redistribution becomes unavailable, **degrade to the ASA-only tier**.
Do not substitute a scraper.

This whole layer is optional: with
``sources.transfermarkt.enable_market_value_overlay: false`` the pipeline must
still run end to end and produce a complete deliverable.

Usage:
    python -m src.data.acquire_transfermarkt [--force]
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json

import requests

from src.utils.config import Config, load_config
from src.utils.logging import get_logger

log = get_logger(__name__)


def acquire(cfg: Config, force: bool = False) -> dict:
    """Download the configured CC0 tables. Returns a provenance manifest.

    Returns a manifest with ``skipped: True`` when the overlay is disabled --
    a no-op, not an error.
    """
    out_dir = cfg.path("raw") / "transfermarkt"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not cfg.overlay_enabled:
        log.warning(
            "market-value overlay DISABLED "
            "(sources.transfermarkt.enable_market_value_overlay=false) -- "
            "skipping download; the ASA-only tier is unaffected"
        )
        manifest = {
            "source": "transfermarkt-datasets (CC0)",
            "skipped": True,
            "reason": "enable_market_value_overlay=false",
            "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
        (out_dir / "_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    base = str(cfg.require("sources", "transfermarkt", "base_url")).rstrip("/")
    tables: list[str] = cfg.require("sources", "transfermarkt", "tables")
    timeout = int(cfg.require("sources", "transfermarkt", "request_timeout_s"))

    manifest: dict = {
        "source": "transfermarkt-datasets (CC0)",
        "skipped": False,
        "repository": cfg.get("sources", "transfermarkt", "repository"),
        "license": cfg.get("sources", "transfermarkt", "license"),
        "base_url": base,
        "upstream_terms_note": (
            "Upstream transfermarkt.com ToS 11.1 prohibits scraping and AI/ML "
            "training on its content. This project does not scrape "
            "transfermarkt.com; it consumes only this CC0 redistribution. "
            "See DATA_SOURCES.md section 4."
        ),
        # The redistribution refreshes weekly and carries no version stamp, so
        # the download date IS the snapshot identity. Record it.
        "snapshot_downloaded_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "tables": {},
    }

    for table in tables:
        dest = out_dir / f"{table}.csv.gz"
        if dest.exists() and not force:
            log.info("cached  %-20s %10d bytes", table, dest.stat().st_size)
        else:
            url = f"{base}/{table}.csv.gz"
            log.info("downloading %s", url)
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            dest.write_bytes(r.content)
            log.info("fetched %-20s %10d bytes", table, len(r.content))

        raw = dest.read_bytes()
        # Row count from the decompressed stream, so the manifest records what
        # the table actually contains rather than only its compressed size.
        with gzip.open(dest, "rt", encoding="utf-8") as fh:
            n_rows = sum(1 for _ in fh) - 1
        manifest["tables"][table] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "rows": n_rows,
        }

    (out_dir / "_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("manifest written: %s", out_dir / "_manifest.json")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config)
    m = acquire(cfg, force=a.force)
    if m.get("skipped"):
        log.info("done: overlay disabled, nothing downloaded")
    else:
        log.info("done: %d tables, %d rows total",
                 len(m["tables"]), sum(t["rows"] for t in m["tables"].values()))


if __name__ == "__main__":
    main()
