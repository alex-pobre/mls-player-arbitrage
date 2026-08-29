"""The historical backtest of brief §29: would ranking on this have been useful?

A club with a fixed annual budget picks N players before each historical season,
using only what was knowable at that prediction date, and the outcomes two years
later are counted. Every strategy the brief names is run beside the model's, and
the one that matters most is **`cheapest`** — literally "pick cheap players",
which is the alternative the Phase 6 gate question names.

Four rules this module is built around
--------------------------------------

**No financial ROI is claimed.** Acquisition costs for incoming players are not
observable in this data: MLS incoming fees are not in the CC0 redistribution in
usable form, and a compensation figure is not a transfer fee. So the budget
constraint is a **compensation** budget, the outcome is labelled **simulated
value creation** per brief §29, and no figure here is a return on an investment
that was never observed.

**The scoreable share of every portfolio is reported beside its outcome.**
METHODOLOGY §17.4 requires it. A market-value outcome exists only for players
Transfermarkt tracked, tracking is not random, and a strategy that happens to
select well-tracked players is measured on a different population from one that
does not. Without the coverage column that difference reads as skill. It is the
single most likely way for this backtest to lie.

**Concentration and downside are first-class, not appendices.** A strategy whose
"total value created" is one Almada and nineteen zeros is a strategy that got
lucky once. Median, the share of the portfolio that fell, and the top
contributor's share of the total all appear in the same table as the headline.

**Random selection is a distribution, not a draw.** It is averaged over many
seeded draws, because a single random portfolio is a coin flip and beating a coin
flip once is not evidence.

Usage:
    python -m src.evaluation.backtest
"""

from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import pandas as pd

from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)


# Every strategy is a function from the season's candidate rows to a score, where
# HIGHER is picked first. The brief's list, plus the two that matter for the gate
# question: the model's own ordering, and the cheap-players ordering it has to
# beat.
def _rank_key(rows: pd.DataFrame, column: str, ascending: bool) -> pd.Series:
    values = pd.to_numeric(rows[column], errors="coerce")
    # A missing value must not win by accident. It sorts last under either
    # direction, and how many rows that removes is reported per strategy.
    return (-values if ascending else values).fillna(-np.inf)


STRATEGIES: dict[str, dict] = {
    # -- the model ---------------------------------------------------------
    "model_predicted_mv_growth": {
        "column": "pred_log_mv_growth", "ascending": False,
        "family": "model",
        "description": "highest predicted market-value growth to T+2"},
    "model_sale_likelihood": {
        "column": "score_sale_t2", "ascending": False, "family": "model",
        "description": "highest sale-classifier RANK (never its probability)"},
    "signal_comp_residual_low": {
        "column": "comp_residual", "ascending": True, "family": "signal",
        "description": "most underpaid relative to performance -- the "
                       "undervaluation direction of the compensation residual"},
    "signal_mv_residual_low": {
        "column": "mv_residual", "ascending": True, "family": "signal",
        "description": "most undervalued relative to performance -- the "
                       "undervaluation direction of the market-value residual"},
    "signal_comp_model_margin": {
        "column": "comp_model_margin", "ascending": False, "family": "signal",
        "description": "Track 1 model's prediction furthest above the naive bar"},

    # -- Phase 6b Part A signals. POST-HOC, METHODOLOGY §19. Reported
    # -- alongside the Phase 6 strategies, never in place of them.
    "signal_6b_trajectory": {
        "column": "trajectory_signal", "ascending": False, "family": "6b_signal",
        "description": "POST-HOC (§19). Improving production across consecutive "
                       "seasons. Null in a player's first observed season, so "
                       "this strategy cannot select 24% of the population"},
    "signal_6b_playing_time_growth": {
        "column": "playing_time_growth", "ascending": False, "family": "6b_signal",
        "description": "POST-HOC (§19). Growing minutes and share of available "
                       "minutes. Same first-season blind spot"},
    "signal_6b_age_curve": {
        "column": "age_curve_deviation", "ascending": False, "family": "6b_signal",
        "description": "POST-HOC (§19). Production above the position's ageing "
                       "curve at that age, curve fitted on training seasons only"},

    # -- the brief §29 baselines -------------------------------------------
    "cheapest": {
        "column": "guaranteed_compensation", "ascending": True,
        "family": "baseline",
        "description": "THE GATE'S OPPONENT: lowest guaranteed compensation, "
                       "i.e. 'pick cheap players'"},
    "highest_current_market_value": {
        "column": "market_value_eur", "ascending": False, "family": "baseline",
        "description": "brief §29 -- highest current market value"},
    "lowest_current_market_value": {
        "column": "market_value_eur", "ascending": True, "family": "baseline",
        "description": "the cheap-players strategy in valuation terms"},
    "highest_performance": {
        "column": "ga_total_p90", "ascending": False, "family": "baseline",
        "description": "brief §29 -- highest on-ball value added per 90"},
    "youngest": {
        "column": "age_at_league_year_end", "ascending": True, "family": "baseline",
        "description": "brief §29 -- youngest players"},
    "highest_goals_p90": {
        "column": "goals_p90", "ascending": False, "family": "baseline",
        "description": "brief §29 -- highest goals per 90"},
    "salary_adjusted_performance": {
        "column": "_salary_adjusted_performance", "ascending": False,
        "family": "baseline",
        "description": "brief §29 -- on-ball value per unit of log compensation"},
    "random": {
        "column": None, "ascending": False, "family": "baseline",
        "description": "brief §29 -- random selection, averaged over seeded draws"},
}

# The Opportunity Score formulations, added only when the scored panel exists.
# Registered here rather than hard-coded into STRATEGIES so a formulation added
# to config appears in the backtest automatically -- a score that can be
# published but not backtested is a score nobody has checked.
SCORE_STRATEGIES: dict[str, dict] = {
    "opportunity_score": {
        "column": "opportunity_score", "ascending": False, "family": "score",
        "description": "the Opportunity Score -- weighted mean of within-season "
                       "component ranks (§17.3)"},
    "opportunity_score_no_valuation": {
        "column": "opportunity_score_no_valuation", "ascending": False,
        "family": "score",
        "description": "computable for EVERY player when the overlay is on, "
                       "using no market-value component -- it still needs the "
                       "overlay for its sale-likelihood component"},
    "opportunity_score_asa_only": {
        "column": "opportunity_score_asa_only", "ascending": False,
        "family": "score",
        "description": "Track 1 and observed compensation only -- the "
                       "formulation that survives with the overlay disabled"},
    "brief_expected_surplus": {
        "column": "brief_expected_surplus", "ascending": False, "family": "score",
        "description": "brief §30's own formula, P(breakout) x projected value "
                       "- cost. Scored so its rejection is a measurement rather "
                       "than a preference; it multiplies an uncalibrated "
                       "probability and substitutes compensation for an "
                       "unobservable acquisition fee."},
}


def register_score_strategies(panel: pd.DataFrame) -> list[str]:
    """Add every Opportunity Score column present in the panel as a strategy."""
    added = []
    for name, spec in SCORE_STRATEGIES.items():
        if spec["column"] in panel.columns and name not in STRATEGIES:
            STRATEGIES[name] = spec
            added.append(name)
    for column in sorted(panel.columns):
        prefix = "opportunity_score_"
        if not column.startswith(prefix) or column in STRATEGIES:
            continue
        if column in {s["column"] for s in SCORE_STRATEGIES.values()}:
            continue
        STRATEGIES[column] = {
            "column": column, "ascending": False, "family": "score_alternative",
            "description": f"alternative weighting `{column[len(prefix):]}` "
                           f"from config -- brief §34 asks for alternative "
                           f"opportunity-score formulations to be tested, not "
                           f"assumed away"}
        added.append(column)
    return added

# Outcomes counted for a selected portfolio. Each is measured only where the
# label exists, and the share where it exists is reported alongside.
OUTCOME_COLUMNS = ("obs_log_mv_growth", "target_mv_doubled_t2",
                   "target_any_fee_transfer_t2", "target_max_transfer_fee_eur_t2")


def add_derived_columns(panel: pd.DataFrame) -> pd.DataFrame:
    """Columns a strategy needs that the panel does not carry directly."""
    out = panel.copy()
    comp = pd.to_numeric(out["guaranteed_compensation"], errors="coerce")
    ga = pd.to_numeric(out.get("ga_total_p90"), errors="coerce")
    # Per unit of LOG compensation, not of compensation: dividing by a raw salary
    # makes the metric a near-pure "cheapest" ranking, which is already a
    # separate strategy and would make this one a duplicate of it.
    out["_salary_adjusted_performance"] = ga / np.log1p(comp).replace(0, np.nan)
    return out


# --------------------------------------------------------------------------
# selection
# --------------------------------------------------------------------------

def budget_for_season(cfg: Config, rows: pd.DataFrame) -> float:
    """The season's compensation budget.

    A multiple of the season's MEDIAN in-population compensation rather than a
    nominal figure, so the constraint means the same thing in 2019 and 2023.
    MLS compensation inflates, and a fixed dollar budget would silently tighten
    across the backtest and be read as the strategies getting worse.
    """
    multiple = float(cfg.require("evaluation", "backtest", "budget_median_multiple"))
    median = float(pd.to_numeric(rows["guaranteed_compensation"],
                                 errors="coerce").median())
    return multiple * median


def select(rows: pd.DataFrame, strategy: str, top_n: int, seed: int,
           budget: float | None = None) -> pd.DataFrame:
    """The portfolio one strategy would have picked in one season."""
    spec = STRATEGIES[strategy]
    if spec["column"] is None:
        return rows.sample(n=min(top_n, len(rows)), random_state=seed)

    if spec["column"] not in rows.columns:
        return rows.iloc[:0]
    order = _rank_key(rows, spec["column"], spec["ascending"])
    ranked = rows.assign(_score=order).sort_values(
        "_score", ascending=False, kind="mergesort")
    # A row whose ranking column is missing is not a candidate at all. Letting
    # it in at the bottom would pad a thin strategy with arbitrary players and
    # flatter it toward the population mean.
    ranked = ranked[np.isfinite(ranked["_score"])]

    if budget is None:
        return ranked.head(top_n)

    comp = pd.to_numeric(ranked["guaranteed_compensation"], errors="coerce").fillna(0.0)
    keep, spent = [], 0.0
    for idx, cost in zip(ranked.index, comp):
        if len(keep) >= top_n:
            break
        # Skipped, not stopped: a club that cannot afford its first choice
        # signs its second, it does not stop recruiting.
        if spent + cost > budget:
            continue
        keep.append(idx)
        spent += cost
    return ranked.loc[keep]


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

def score_portfolio(portfolio: pd.DataFrame, population: pd.DataFrame) -> dict:
    """What happened to a selected portfolio, and how much of it is even visible."""
    n = len(portfolio)
    if n == 0:
        return {"n_selected": 0, "scoreable": None}

    growth = pd.to_numeric(portfolio["obs_log_mv_growth"], errors="coerce").dropna()
    breakout = portfolio["target_mv_doubled_t2"].astype("boolean")
    sold = portfolio["target_any_fee_transfer_t2"].astype("boolean")

    mv_now = pd.to_numeric(portfolio["market_value_eur"], errors="coerce")
    mv_then = np.expm1(pd.to_numeric(portfolio["target_log_mv_t2"], errors="coerce"))
    created = (mv_then - mv_now).dropna()

    out = {
        "n_selected": int(n),
        # §17.4: the scoreable share travels with the outcome, always.
        "scoreable_growth": round(float(len(growth) / n), 4),
        "scoreable_growth_n": int(len(growth)),
        "population_scoreable_growth": round(float(
            pd.to_numeric(population["obs_log_mv_growth"], errors="coerce")
            .notna().mean()), 4),
        "median_log_mv_growth": round(float(growth.median()), 4) if len(growth) else None,
        "mean_log_mv_growth": round(float(growth.mean()), 4) if len(growth) else None,
        "breakout_rate": (round(float(breakout.dropna().mean()), 4)
                          if breakout.notna().any() else None),
        "breakout_n": int(breakout.notna().sum()),
        "sale_rate": (round(float(sold.dropna().mean()), 4)
                      if sold.notna().any() else None),
        "sale_n": int(sold.notna().sum()),
        "mean_age": round(float(pd.to_numeric(
            portfolio["age_at_league_year_end"], errors="coerce").mean()), 2),
        "total_compensation_usd": float(pd.to_numeric(
            portfolio["guaranteed_compensation"], errors="coerce").fillna(0).sum()),
    }

    # DOWNSIDE. A median hides that a third of the portfolio fell.
    if len(growth):
        out["share_that_fell"] = round(float((growth < 0).mean()), 4)
        out["p10_log_mv_growth"] = round(float(growth.quantile(0.10)), 4)

    # SIMULATED VALUE CREATION, and it is called that deliberately: acquisition
    # cost is not observed, so this is a change in a third party's valuation and
    # not a return on anything.
    if len(created):
        total = float(created.sum())
        out["simulated_value_creation_eur"] = round(total, 0)
        out["median_value_change_eur"] = round(float(created.median()), 0)
        # CONCENTRATION. One Almada and nineteen zeros is not a strategy.
        gains = created[created > 0]
        out["top_contributor_share"] = (
            round(float(gains.max() / gains.sum()), 4) if len(gains) and gains.sum() > 0
            else None)
        out["top_3_contributor_share"] = (
            round(float(gains.nlargest(3).sum() / gains.sum()), 4)
            if len(gains) and gains.sum() > 0 else None)
    return out


def run_strategy(cfg: Config, panel: pd.DataFrame, strategy: str, top_n: int,
                 seed: int, budget_constrained: bool) -> dict:
    """One strategy across every scored season."""
    draws = int(cfg.require("evaluation", "backtest", "random_draws"))
    rows = []
    for season, block in panel.groupby("season"):
        budget = budget_for_season(cfg, block) if budget_constrained else None
        if strategy == "random":
            # Averaged over seeded draws: a single random portfolio is a coin
            # flip, and beating a coin flip once is not evidence.
            per_draw = [score_portfolio(select(block, strategy, top_n, seed + i, budget),
                                        block) for i in range(draws)]
            scored = _average_draws(per_draw)
            scored["draws"] = draws
        else:
            scored = score_portfolio(select(block, strategy, top_n, seed, budget), block)
        rows.append({"season": int(season), **scored})

    selected = [r.get("n_selected", 0) for r in rows]
    return {
        "strategy": strategy,
        "family": STRATEGIES[strategy]["family"],
        "description": STRATEGIES[strategy]["description"],
        "top_n": top_n,
        "budget_constrained": budget_constrained,
        # A strategy whose ranking column is absent selects nobody, and every
        # pooled figure for it is then a mean of an empty list rendered as zero
        # -- which reads in a table as "this strategy produced no growth"
        # rather than "this strategy did not run". Three of brief section 29's
        # baselines did exactly that on the first run, because the panel was
        # not carrying their performance columns.
        "ran": bool(sum(selected) > 0),
        "mean_selected": round(float(np.mean(selected)), 2) if selected else 0.0,
        "by_season": rows,
        "pooled": _pool(rows) if sum(selected) else
                  {"seasons": len(rows),
                   "error": "the ranking column is absent from the panel, so "
                            "this strategy selected no players and has no result"},
    }


def _average_draws(per_draw: list[dict]) -> dict:
    keys = {k for d in per_draw for k, v in d.items() if isinstance(v, (int, float))}
    out = {}
    for k in keys:
        values = [d[k] for d in per_draw if isinstance(d.get(k), (int, float))]
        out[k] = round(float(np.mean(values)), 4) if values else None
    out["n_selected"] = int(round(out.get("n_selected", 0)))
    return out


def _pool(rows: list[dict]) -> dict:
    """Season means, and the spread, because five seasons is five numbers."""
    out = {}
    for key in ("median_log_mv_growth", "breakout_rate", "sale_rate",
                "share_that_fell", "scoreable_growth", "top_contributor_share",
                "mean_age", "simulated_value_creation_eur",
                "median_value_change_eur", "p10_log_mv_growth",
                "total_compensation_usd"):
        values = [r[key] for r in rows if r.get(key) is not None]
        if not values:
            continue
        out[f"{key}_mean"] = round(float(np.mean(values)), 4)
        out[f"{key}_min"] = round(float(np.min(values)), 4)
        out[f"{key}_max"] = round(float(np.max(values)), 4)
    out["seasons"] = len(rows)
    return out


# --------------------------------------------------------------------------

def bootstrap_interval(panel: pd.DataFrame, strategy: str, top_n: int,
                       cfg: Config, seed: int, metric: str,
                       resamples: int) -> dict:
    """A confidence interval on a strategy's headline outcome (brief §34).

    Resamples the SELECTED PLAYERS within each season, not the seasons, because
    with five seasons a season-level bootstrap has five distinct values to draw
    from and its interval would be an artefact of that. Player-level resampling
    measures what it can honestly measure: how much of the outcome is the
    particular twenty players rather than the strategy.

    It does not capture season-to-season variation, and the per-season table
    beside it is what shows that.
    """
    rng = np.random.default_rng(seed)
    # The selection does not change between resamples -- only which of the
    # selected players are drawn does. Computing it once per season instead of
    # once per resample is the difference between seconds and minutes.
    selections = [(select(block, strategy, top_n, seed, None), block)
                  for _, block in panel.groupby("season")]
    selections = [(picked, block) for picked, block in selections if not picked.empty]

    values = []
    for _ in range(resamples):
        per_season = []
        for picked, block in selections:
            resampled = picked.iloc[rng.integers(0, len(picked), len(picked))]
            scored = score_portfolio(resampled, block)
            if scored.get(metric) is not None:
                per_season.append(scored[metric])
        if per_season:
            values.append(float(np.mean(per_season)))
    if not values:
        return {"metric": metric, "usable": False}
    return {
        "metric": metric, "usable": True, "resamples": resamples,
        "point": round(float(np.mean(values)), 4),
        "ci_low": round(float(np.percentile(values, 2.5)), 4),
        "ci_high": round(float(np.percentile(values, 97.5)), 4),
        "note": ("Players resampled within season. Does not capture "
                 "season-to-season variation -- the per-season table does."),
    }


def run(cfg: Config, panel: pd.DataFrame) -> dict:
    seed = int(cfg.require("project", "random_seed"))
    top_n = int(cfg.require("evaluation", "backtest", "top_n"))
    resamples = int(cfg.require("evaluation", "backtest", "bootstrap_resamples"))

    scored = add_derived_columns(panel[panel["scored_fold"].astype(bool)])
    registered = register_score_strategies(scored)

    results = {"top_n": top_n, "seasons": sorted(int(s) for s in scored["season"].unique()),
               "score_strategies_registered": registered,
               "budget": {}, "strategies": {}, "bootstrap": {}}

    for budget_constrained in (False, True):
        key = "budget_constrained" if budget_constrained else "top_n_only"
        results["strategies"][key] = {
            name: run_strategy(cfg, scored, name, top_n, seed, budget_constrained)
            for name in STRATEGIES}

    results["budget"] = {
        "rule": cfg.require("evaluation", "backtest", "budget_median_multiple"),
        "by_season": {int(s): round(budget_for_season(cfg, b), 0)
                      for s, b in scored.groupby("season")},
        "note": ("A COMPENSATION budget, not a transfer budget. Acquisition "
                 "costs for incoming players are not observable in this data, "
                 "so brief §29's prohibition on an ROI claim binds and no "
                 "figure here is a return."),
    }

    for name in ("opportunity_score", "model_predicted_mv_growth",
                 "signal_mv_residual_low", "signal_comp_residual_low",
                 "signal_6b_age_curve", "signal_6b_trajectory",
                 "signal_6b_playing_time_growth",
                 "cheapest", "random"):
        if name not in STRATEGIES:
            continue
        results["bootstrap"][name] = bootstrap_interval(
            scored, name, top_n, cfg, seed, "median_log_mv_growth", resamples)

    return {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            **results}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)

    # The scored panel when it exists, so the Opportunity Score is backtested
    # rather than merely published. Falls back to the raw panel so the backtest
    # still runs before the score has been built.
    scored_path = cfg.path("processed") / "opportunity_scores.parquet"
    path = scored_path if scored_path.exists() else (
        cfg.path("processed") / "oos_predictions.parquet")
    if not path.exists():
        raise SystemExit("run `python -m src.evaluation.oos` first")
    log.info("reading %s", path.name)

    out = run(cfg, pd.read_parquet(path))
    jsonio.write(out, cfg.path("reports") / "backtest.json")
    log.info("wrote %s", cfg.path("reports") / "backtest.json")

    for key, block in out["strategies"].items():
        log.info("=== %s, top %d ===", key, out["top_n"])
        ordered = sorted(block.items(),
                         key=lambda kv: -(kv[1]["pooled"].get(
                             "median_log_mv_growth_mean") or -9))
        for name, res in ordered:
            if not res["ran"]:
                log.warning("  %-30s DID NOT RUN -- %s", name,
                            res["pooled"]["error"])
                continue
            p = res["pooled"]
            log.info("  %-30s growth %+.4f  breakout %.3f  sale %.3f  "
                     "fell %.2f  scoreable %.2f  age %.1f",
                     name, p.get("median_log_mv_growth_mean") or float("nan"),
                     p.get("breakout_rate_mean") or float("nan"),
                     p.get("sale_rate_mean") or float("nan"),
                     p.get("share_that_fell_mean") or float("nan"),
                     p.get("scoreable_growth_mean") or float("nan"),
                     p.get("mean_age_mean") or float("nan"))


if __name__ == "__main__":
    main()
