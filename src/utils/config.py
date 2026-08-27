"""Configuration loading and path resolution.

Every module reads settings through :func:`load_config` rather than hard-coding
values, so a change in ``config/config.yaml`` propagates through acquisition,
entity resolution and quality checks alike.
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = "config/config.yaml"
_ENV_OVERRIDE = "MLS_ARBITRAGE_CONFIG"


def project_root() -> Path:
    """Repository root, resolved from this file's location."""
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    """Parsed configuration with convenience accessors.

    ``raw`` holds the untouched YAML mapping; the helpers below cover the
    handful of lookups that happen everywhere.
    """

    raw: dict[str, Any]
    source_path: Path

    # -- generic access ---------------------------------------------------

    def get(self, *keys: str, default: Any = None) -> Any:
        """Traverse nested keys, e.g. ``cfg.get("sources", "asa", "base_url")``."""
        node: Any = self.raw
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node

    def require(self, *keys: str) -> Any:
        """Like :meth:`get`, but raises rather than returning a silent default."""
        sentinel = object()
        value = self.get(*keys, default=sentinel)
        if value is sentinel:
            raise KeyError(f"missing required config key: {'.'.join(keys)}")
        return value

    # -- paths ------------------------------------------------------------

    def path(self, layer: str) -> Path:
        """Absolute path to a data layer (``raw``, ``interim``, ``processed``,
        ``external``) or ``reports``. Created if absent."""
        rel = self.require("paths", layer)
        p = project_root() / rel
        p.mkdir(parents=True, exist_ok=True)
        return p

    # -- frequently used values -------------------------------------------

    @property
    def as_of_date(self) -> dt.date:
        """Snapshot date. Records dated after this are future information."""
        return dt.date.fromisoformat(str(self.require("project", "as_of_date")))

    @property
    def seasons(self) -> list[int]:
        """All seasons the pipeline acquires, inclusive."""
        return list(range(int(self.require("seasons", "first")),
                          int(self.require("seasons", "last")) + 1))

    @property
    def completed_seasons(self) -> list[int]:
        """Seasons that had finished at ``as_of_date``.

        In-progress seasons are excluded from checks that assume a full
        season of matches (row-count floors, minutes distributions).
        """
        in_progress = set(self.get("seasons", "in_progress", default=[]) or [])
        return [s for s in self.seasons if s not in in_progress]

    @property
    def overlay_enabled(self) -> bool:
        """Whether the Transfermarkt market-value overlay is active.

        When False the pipeline must still run end to end and produce a
        complete ASA-only deliverable (Phase 1 gate condition 2).
        """
        return bool(self.require("sources", "transfermarkt",
                                 "enable_market_value_overlay"))


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Load configuration from ``path``, ``$MLS_ARBITRAGE_CONFIG``, or the default."""
    chosen = path or os.environ.get(_ENV_OVERRIDE) or DEFAULT_CONFIG_PATH
    p = Path(chosen)
    if not p.is_absolute():
        p = project_root() / p
    if not p.exists():
        raise FileNotFoundError(f"config not found: {p}")
    with open(p, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping, got {type(data).__name__}: {p}")
    return Config(raw=data, source_path=p)
