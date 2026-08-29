"""Render the Phase 6 results into a document a reviewer can argue with.

Three rules govern the layout, and all three come from METHODOLOGY §17.

**A verdict appears with its pre-registered threshold beside it.** §17.1's
PASS/WEAK/FAIL and §17.5's stability states are printed with the number they
were tested against, so a reader can check the arithmetic rather than trust the
word.

**The scoreable share sits in the same row as every backtest outcome.** §17.4
requires it. A strategy that selects well-tracked players is measured on a
different population from one that does not, and in separate tables that
difference reads as skill.

**A signal's direction is printed next to its increment.** An increment in R² is
direction-agnostic, so a signal that predicts the outcome backwards still adds
explanatory power — and the compensation residual does exactly that against the
pre-registered baseline. A table showing only the increment would report that as
a success.

Usage:
    python -m src.evaluation.report
"""

from __future__ import annotations

import argparse
import json

from src.utils.config import Config, load_config
from src.utils.logging import get_logger

log = get_logger(__name__)

VERDICT_MARK = {"PASS": "✅", "WEAK": "⚠️", "FAIL": "❌", "NOT SCOREABLE": "—"}


def _f(value, digits: int = 4, dash: str = "—") -> str:
    if value is None:
        return dash
    if isinstance(value, float):
        return f"{value:+.{digits}f}" if digits <= 4 else f"{value:.{digits}f}"
    return str(value)


def _plain(value, digits: int = 3, dash: str = "—") -> str:
    return dash if value is None else (f"{value:.{digits}f}"
                                       if isinstance(value, float) else str(value))


# --------------------------------------------------------------------------

def signal_section(signal: dict) -> list[str]:
    L = [
        "## 1. The undervaluation signal (METHODOLOGY §17.1, brief §31)",
        "",
        "The test is **nested**: every comparison is against a model that already "
        "knows the player's price. An increment here is what performance-implied "
        "price adds *beyond* what the player already costs, which is what the "
        "gate question means by \"beyond pick cheap players\".",
        "",
        f"_{signal['family_note']}_",
        "",
        "**Baseline:** " + ", ".join(f"`{c}`" for c in signal["price_baseline"]["columns"])
        + ", each with a missingness indicator. "
        + signal["price_baseline"]["note"],
        "",
    ]

    for baseline, title, preamble in (
        ("price", "1.1 Against the price alone — the pre-registered test",
         "These are the §17.1 verdicts. Nothing below re-specifies them."),
        ("price_and_age", "1.2 Against price **and age** — a post-hoc diagnostic",
         "Added after the §17.1 results, and labelled post-hoc because it was. "
         "The compensation residual cleared §17.1 with its coefficient pointing "
         "the *wrong way* in every fold, and age is the obvious mechanism: MLS "
         "pays veterans more, so a young player's performance-implied "
         "compensation is low, his residual is high, and young players "
         "appreciate. This asks what is left once the baseline knows his age."),
    ):
        rows = [c for c in signal["comparisons"]
                if c["family"] == "linear" and c["baseline"] == baseline
                and c.get("phase", "6") == "6"]
        L += [f"### {title}", "", preamble, "",
              "| Signal | Outcome | Metric | Price only | + signal | Increment | "
              "Folds + | Verdict | Direction |",
              "| --- | --- | :---: | ---: | ---: | ---: | :---: | :---: | :---: |"]
        for c in rows:
            mark = VERDICT_MARK.get(c["verdict"], "")
            material = "" if c["material"] else " ·immaterial"
            L.append(
                f"| `{c['signal']}` | {c['outcome_label']} | {c['metric'].upper()} "
                f"| {_plain(c['mean_price_only'], 4)} "
                f"| {_plain((c['mean_price_only'] or 0) + (c['mean_increment'] or 0), 4)} "
                f"| **{_f(c['mean_increment'])}** "
                f"| {c['folds_positive']}/{c['folds_scored']} "
                f"| {mark} {c['verdict']}{material} "
                f"| {c['coefficient_signs_match_theory'] or '—'} |")
        L += ["", "*Direction* counts the folds whose fitted coefficient has the "
              "sign the undervaluation story predicts. A signal can add "
              "explanatory power while pointing the wrong way, and that column "
              "is the only place the difference shows.", ""]

    t1 = signal["track_1"]
    L += [
        "### 1.3 §17.2 — is Track 1 a product or a control?",
        "",
        f"**Signals tested:** {', '.join('`' + s + '`' for s in t1['signals_tested'])} "
        f"over {t1['comparisons']} pre-registered comparisons.",
        "",
        f"**Comparisons reaching PASS:** "
        + (", ".join(f"`{p}`" for p in t1["passing"]) if t1["passing"] else "none"),
        "",
        f"**Verdict: Track 1 is a "
        f"{'CONTROL' if t1['track_1_is_a_control'] else 'PRODUCT'}.**",
        "",
        t1["consequence"],
        "",
    ]
    return L


def backtest_section(bt: dict) -> list[str]:
    L = [
        "## 2. The historical backtest (brief §29)",
        "",
        f"A club fills **{bt['top_n']} slots** before each season from the players "
        f"it could see at that prediction date, and the outcomes two years later "
        f"are counted. Seasons {bt['seasons'][0]}–{bt['seasons'][-1]}.",
        "",
        "**No return on investment is claimed anywhere here.** " + bt["budget"]["note"],
        "",
    ]
    any_outcome = any(
        r["pooled"].get("median_log_mv_growth_mean") is not None
        for r in bt["strategies"]["top_n_only"].values())
    if not any_outcome:
        L += ["> **No strategy has a scoreable outcome in this configuration.** "
              "The backtest's outcome is market-value growth, which the "
              "Transfermarkt overlay supplies. With the overlay disabled the "
              "selection runs and there is nothing to score it against — which "
              "is a property of the ASA-only tier, not a failure of the "
              "backtest, and is stated rather than rendered as a table of "
              "dashes.", ""]
    for key, title in (("top_n_only", "2.1 Top 20, unconstrained"),
                       ("budget_constrained", "2.2 Top 20 within the compensation budget")):
        block = bt["strategies"][key]
        ordered = sorted(block.items(),
                         key=lambda kv: -(kv[1]["pooled"].get(
                             "median_log_mv_growth_mean") or -99))
        L += [f"### {title}", "",
              "| Strategy | Median log MV growth | Breakout | Sale | Share that fell "
              "| **Scoreable** | Top-1 share | Mean age | n |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name, res in ordered:
            if not res.get("ran"):
                L.append(f"| `{name}` | _did not run — {res['pooled'].get('error', '')}_ "
                         "| | | | | | | |")
                continue
            p = res["pooled"]
            L.append(
                f"| `{name}` | **{_f(p.get('median_log_mv_growth_mean'), 3)}** "
                f"| {_plain(p.get('breakout_rate_mean'))} "
                f"| {_plain(p.get('sale_rate_mean'))} "
                f"| {_plain(p.get('share_that_fell_mean'), 2)} "
                f"| **{_plain(p.get('scoreable_growth_mean'), 2)}** "
                f"| {_plain(p.get('top_contributor_share_mean'), 2)} "
                f"| {_plain(p.get('mean_age_mean'), 1)} "
                f"| {res.get('mean_selected')} |")
        L += ["", "**Scoreable** is the share of the selected portfolio whose "
              "market-value outcome exists at all. §17.4 puts it in this table "
              "rather than a separate one: a strategy that selects "
              "well-tracked players is measured on a different population from "
              "one that does not, and the difference would otherwise read as "
              "skill.", ""]

    block = bt["strategies"]["top_n_only"]
    ordered = sorted(block.items(),
                     key=lambda kv: -(kv[1]["pooled"].get(
                         "simulated_value_creation_eur_mean") or -1e18))
    L += ["### 2.3 Simulated value creation (brief §29)", "",
          "The change in a third party's valuation across the two years, summed "
          "over the selected portfolio and averaged across seasons. **It is "
          "called simulated because it is not a return**: no acquisition fee "
          "was observed, nothing was bought, and no cost was netted off. Brief "
          "§29 forbids an ROI claim without observable acquisition costs, and "
          "this project does not have them.",
          "",
          "The concentration column is the reason the total is not the "
          "headline: a portfolio whose gain is one player is a portfolio that "
          "got lucky once.",
          "",
          "| Strategy | Simulated value creation | Median change per player | "
          "Top-1 share of gains | Portfolio compensation |",
          "| --- | ---: | ---: | ---: | ---: |"]
    for name, res in ordered:
        if not res.get("ran"):
            continue
        p_ = res["pooled"]
        created = p_.get("simulated_value_creation_eur_mean")
        L.append(
            f"| `{name}` | "
            + (f"€{created:,.0f}" if created is not None else "—")
            + " | "
            + (f"€{p_['median_value_change_eur_mean']:,.0f}"
               if p_.get("median_value_change_eur_mean") is not None else "—")
            + f" | {_plain(p_.get('top_contributor_share_mean'), 2)} | "
            + (f"${p_['total_compensation_usd_mean']:,.0f}"
               if p_.get("total_compensation_usd_mean") is not None else "—")
            + " |")
    L += [""]

    L += ["### 2.4 Bootstrap intervals on the headline outcome (brief §34)", "",
          "| Strategy | Median log MV growth | 95% interval |",
          "| --- | ---: | :---: |"]
    for name, b in bt["bootstrap"].items():
        if not b.get("usable"):
            continue
        L.append(f"| `{name}` | {_f(b['point'], 3)} "
                 f"| [{_f(b['ci_low'], 3)}, {_f(b['ci_high'], 3)}] |")
    first = next((b for b in bt["bootstrap"].values() if b.get("usable")), None)
    if first:
        L += ["", f"_{first['note']}_", ""]
    return L


def opportunity_section(op: dict) -> list[str]:
    L = [
        "## 3. The Opportunity Score (brief §30, METHODOLOGY §17.3)",
        "",
        f"**{op['formulation']}**",
        "",
        "### 3.1 Components, each labelled as brief §30 requires",
        "",
        "| Component | Weight | Provenance | Direction | Requires | Note |",
        "| --- | ---: | :---: | --- | :---: | --- |",
    ]
    for c in op["components"]:
        needs = ("market value" if c["requires_market_value"]
                 else "overlay" if c.get("requires_transfermarkt") else "none")
        L.append(f"| {c['label']} | {_plain(c['weight'], 2)} | **{c['provenance']}** "
                 f"| {c['direction']} | {needs} | {c['note']} |")

    L += ["", "### 3.2 Who can be scored, and who cannot", "",
          "Three of the five weighted components need a market value. The score "
          "is therefore computable for a **non-random majority** of the "
          "population, and the players it cannot score are systematically "
          "cheaper.", "",
          f"_{op.get('tier_note', '')}_", "",
          "| Season | Population | Full score | No-valuation | ASA-only | "
          "Mean comp, scoreable | Mean comp, unscoreable |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in op["coverage"]["by_season"]:
        def pct(key):
            value = row.get(f"scoreable_{key}")
            return "—" if value is None else f"{100 * value:.0f}%"

        def money(key):
            value = row.get(key)
            return "—" if value is None else f"${value:,.0f}"

        L.append(
            f"| {row['season']} | {row['population']} "
            f"| {pct('opportunity_score')} "
            f"| {pct('opportunity_score_no_valuation')} "
            f"| {pct('opportunity_score_asa_only')} "
            f"| {money('mean_guaranteed_compensation_scoreable')} "
            f"| {money('mean_guaranteed_compensation_unscoreable')} |")

    L += ["", "### 3.3 Do the components say different things?", "",
          "| Component A | Component B | Spearman |",
          "| --- | --- | ---: |"]
    for row in op["component_correlations"][:6]:
        L.append(f"| `{row['a']}` | `{row['b']}` | {_plain(row['spearman'], 3)} |")
    L += ["", "A composite whose components correlate strongly is one component "
          "with a committee, and the weighting is then decoration.", ""]
    return L


def robustness_section(rb: dict) -> list[str]:
    v = rb["verdict"]
    L = [
        "## 4. Robustness and stability (brief §34, §48, METHODOLOGY §17.5)",
        "",
        f"**Verdict: {v['state']}.** {v['consequence']}",
        "",
        f"Thresholds set in advance: unstable below "
        f"{v['thresholds']['unstable_below']}, qualified below "
        f"{v['thresholds']['qualified_below']}.",
        "",
        f"**{v['split_note']}**",
        "",
        "| Specification family | Mean top-N overlap | State |",
        "| --- | ---: | --- |",
    ] + [
        f"| {name.replace('_', ' ')} | {_plain(f['mean_overlap'], 3)} | {f['state']} |"
        for name, f in v.get("by_family", {}).items()
    ] + [
        "",
        f"### 4.1 Top-{rb['top_n']} overlap under alternative weightings",
        "",
        "| Specification | Mean overlap with the default |",
        "| --- | ---: |",
    ]
    for row in rb["weighting"]["comparisons"]:
        L.append(f"| `{row['specification']}` | {_plain(row['mean_overlap'], 3)} |")

    L += ["", f"### 4.2 Top-{rb['top_n']} overlap under input perturbation", "",
          f"_{rb['seed']['note']}_", "",
          "| Seed | Mean overlap |", "| --- | ---: |"]
    for row in rb["seed"]["comparisons"]:
        L.append(f"| {row['seed']} | {_plain(row['mean_overlap'], 3)} |")

    pw = rb["prospective_weighting"]
    L += ["", "### 4.3 Choosing the weighting without using the answer", "",
          "Picking the winning formulation from §2's table would be choosing a "
          "specification on the only test set this project has. This selects "
          "prospectively instead — before each season, use whichever "
          "formulation had the best outcome on the seasons already finished.",
          "",
          "| | Mean median log MV growth |", "| --- | ---: |",
          f"| Chosen forward-only, {pw['folds_scored']} folds "
          f"| {_f(pw['prospective_mean'], 3)} |",
          f"| The fixed default weighting | {_f(pw['fixed_default_mean'], 3)} |",
          f"| Best in hindsight — achievable by nobody "
          f"| {_f(pw['best_in_hindsight_mean'], 3)} |",
          "", f"_{pw['note']}_", ""]

    L += ["### 4.4 Alternative breakout thresholds", "",
          "2× is a transparent choice rather than a fitted one, so this is where "
          "the inspection happens.", "",
          "| Multiple | Population rate | Opportunity Score | `cheapest` | `youngest` |",
          "| ---: | ---: | ---: | ---: | ---: |"]
    for row in rb["breakout_threshold"]["by_multiple"]:
        L.append(f"| {row['multiple']}× | {_plain(row.get('population_rate'))} "
                 f"| {_plain(row.get('opportunity_score_rate'))} "
                 f"| {_plain(row.get('cheapest_rate'))} "
                 f"| {_plain(row.get('youngest_rate'))} |")

    L += ["", "### 4.5 Stability across the population (brief §48)", "",
          "Rank correlation between the Opportunity Score and observed "
          "market-value growth, within each subgroup. A model can be useful "
          "overall and useless for centre-backs, and a pooled number cannot "
          "show that.", ""]
    for axis, block in rb["subgroups"].items():
        negative = block["groups_with_negative_association"]
        L += [f"**{axis.replace('_', ' ')}** — Spearman from "
              f"{_plain(block['min'])} to {_plain(block['max'])}, spread "
              f"{_plain(block['spread'])}"
              + (f". **Negative in: {', '.join(negative)}**" if negative else
                 ". Positive in every group.") ,
              "",
              "| Group | n scoreable | n total | Spearman | Median growth |",
              "| --- | ---: | ---: | ---: | ---: |"]
        for row in block["by_group"]:
            L.append(f"| {row['group']} | {row['n_scoreable']} | {row['n_total']} "
                     f"| {_plain(row['spearman_score_vs_growth'])}"
                     f"{'' if row['reliable'] else ' _(n<30)_'} "
                     f"| {_f(row['median_growth'], 3)} |")
        L.append("")
    return L


def exploration_section(signal: dict, growth: dict | None,
                        panel_summary: dict | None) -> list[str]:
    """Phase 6b — post-hoc, and labelled post-hoc in every heading."""
    L = [
        "## 5. Phase 6b — post-hoc exploration (METHODOLOGY §19)",
        "",
        "> **Everything in this section is POST-HOC.** §17 stands exactly as "
        "written. Nothing here replaces a pre-registered result, and no Phase 6 "
        "verdict above has been recomputed because of anything below. §17.2's "
        "resolver cannot see these signals by construction.",
        "",
        "Brief §31 lists several candidate signals and Phase 6 tested "
        "essentially one — residuals of a price against performance. That is a "
        "finding about residuals rather than about §31, so three further "
        "signals and four target specifications were tried. §19.4 binds this to "
        "reporting all of them, whichever way they fell.",
        "",
        "### 5.1 Part A — three further §31 signals",
        "",
        "**Age is in the baseline from the start** (§19.4), so the primary "
        "table is against `price_and_age`. The price-only baseline follows it, "
        "for continuity with §1.",
        "",
    ]

    for baseline, title in (
        ("price_and_age", "Against price and age — the primary 6b baseline"),
        ("price", "Against price alone — secondary, for continuity"),
    ):
        for family in ("linear", "tree"):
            rows = [c for c in signal["comparisons"]
                    if c.get("phase") == "6b" and c["baseline"] == baseline
                    and c["family"] == family]
            if not rows:
                continue
            L += [f"**{title} · {family}**", "",
                  "| Signal | Outcome | Metric | Increment | Folds + | Verdict | Direction |",
                  "| --- | --- | :---: | ---: | :---: | :---: | :---: |"]
            for c in rows:
                mark = VERDICT_MARK.get(c["verdict"], "")
                material = "" if c["material"] else " ·immaterial"
                L.append(
                    f"| `{c['signal']}` | {c['outcome_label']} "
                    f"| {c['metric'].upper()} | **{_f(c['mean_increment'])}** "
                    f"| {c['folds_positive']}/{c['folds_scored']} "
                    f"| {mark} {c['verdict']}{material} "
                    f"| {c['coefficient_signs_match_theory'] or '—'} |")
            L.append("")

    if panel_summary and "exploration_signal_coverage" in panel_summary:
        cov = panel_summary["exploration_signal_coverage"]
        L += ["**Who these signals cannot see.**", "", f"_{cov['note']}_", "",
              "| Signal | Coverage | Scored | Missing | Mean age scored | "
              "Mean age missing | Share of missing that is a first season |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in cov["by_signal"]:
            L.append(
                f"| `{row['signal']}` | {100 * row['coverage']:.0f}% "
                f"| {row['n_scored']} | {row['n_missing']} "
                f"| {_plain(row.get('mean_age_scored'), 1)} "
                f"| {_plain(row.get('mean_age_missing'), 1)} "
                f"| {_plain(row.get('share_of_missing_that_is_a_first_season'), 2)} |")
        L.append("")

    if growth and growth.get("by_target"):
        L += ["### 5.2 Part B — a growth target for Track 1", "",
              f"_{growth['expectation_recorded_in_advance']}_", "",
              "| Target | Best model | R² | Naive baseline | **Margin over naive** "
              "| Folds + | Target SD |",
              "| --- | --- | ---: | ---: | ---: | :---: | ---: |"]
        for name, block in growth["by_target"].items():
            L.append(
                f"| `{name}` | {block['best_model']} "
                f"| {_plain(block['mean_r2'][block['best_model']], 4)} "
                f"| {_plain(block['naive_baseline_r2'], 4)} "
                f"| **{_f(block['margin_over_naive'])}** "
                f"| {block['margin_positive_folds']} "
                f"| {_plain(block['mean_target_sd'], 3)} |")
        slopes = {k: v["fitted_slope_of_T2_on_T"]
                  for k, v in growth.get("fold_diagnostics", {}).items()}
        L += ["", f"Fitted slope of T+2 compensation on T compensation, per fold: "
              f"{slopes}. **It is not 1.** `growth` fixes it at 1 by "
              "construction and therefore leaves a systematic function of the "
              "current salary inside the target; `growth_residual` fits it and "
              "removes it, which is why their naive baselines differ so much.",
              ""]

        comp = growth.get("comparison", {})
        if comp.get("applicable"):
            L += ["### 5.3 Part C — the comparison is the finding (§19.3)", "",
                  comp["reading"], "",
                  "| Target | Best R² | Naive baseline R² | Margin |",
                  "| --- | ---: | ---: | ---: |"]
            for row in comp["rows"]:
                L.append(f"| `{row['target']}` | {_plain(row['best_model_r2'], 4)} "
                         f"| {_plain(row['naive_baseline_r2'], 4)} "
                         f"| **{_f(row['margin_over_naive'])}** |")
            L += ["", f"Largest margin: **`{comp['best_margin_target']}`**.", ""]
    return L


def detection_and_coverage_section(floor: dict | None,
                                   gap: dict | None) -> list[str]:
    """Phase 6c — the detection floor, and the first-season coverage gap."""
    L = ["## 6. Phase 6c — what this design could and could not have seen "
         "(METHODOLOGY §21)", "",
         "> **POST-HOC.** Both parts are reported alongside the pre-registered "
         "Phase 6 result and the Phase 6b exploration. Neither re-specifies "
         "anything, and neither searches for a positive finding.", ""]

    if floor and floor.get("headline", {}).get("usable"):
        h = floor["headline"]
        a = floor["assumptions"]
        L += ["### 6.1 The detection floor (Part 1)", "",
              f"**{h['sentence']}**", "",
              f"**{h['verdict']}**", "",
              f"Assumptions: two-sided α = {a['alpha']}, power = {a['power']}, "
              f"{a['test']}. The standard deviation is {a['sd_estimated_from']}.",
              "",
              "| Comparison | Observed | Detection floor | 95% interval on the floor "
              "| Floor ÷ observed | p |",
              "| --- | ---: | ---: | :---: | ---: | ---: |"]
        for c in floor["ordering_arm"]["comparisons"]:
            paired = c["paired"]
            if not paired.get("usable"):
                continue
            L.append(
                f"| `{c['treatment']}` vs `{c['control']}` "
                f"| {_f(paired['observed_mean_difference'], 3)} "
                f"| **{_plain(paired['mde'], 3)}** "
                f"| [{_plain(paired['mde_ci'][0], 2)}, {_plain(paired['mde_ci'][1], 2)}] "
                f"| {_plain(paired['mde_over_observed'], 2)}× "
                f"| {_plain(paired['observed_p_two_sided'], 3)} |")

        primary = next((c for c in floor["ordering_arm"]["comparisons"]
                        if c["treatment"] == "model_predicted_mv_growth"
                        and c["control"] == "cheapest"), None)
        if primary:
            units = primary.get("mde_in_reader_units", {})
            optimistic = primary.get("player_level_optimistic", {})
            L += ["", "**In units a reader can weigh.** A floor of "
                  f"{units.get('log_growth_difference')} log points is a "
                  f"**{units.get('end_value_pct_difference')}%** difference in "
                  f"end-of-window value — on a twenty-player portfolio at the "
                  f"median selected market value of "
                  f"€{units.get('median_selected_market_value_eur', 0):,.0f}, "
                  f"about €{units.get('illustrative_portfolio_difference_eur', 0):,.0f}. "
                  f"_{units.get('caveat', '')}_", ""]
            if optimistic.get("usable"):
                L += [f"A player-level calculation gives "
                      f"{optimistic['mde']:.3f} on "
                      f"{optimistic['n_per_group']} players per strategy. "
                      f"_{optimistic['caveat']}_", ""]

        L += ["**The fit-increment arm.** Better powered relative to its "
              "effects, and not uniformly so.", "",
              "| Signal | Outcome | Phase | Observed | Floor | Floor ÷ observed "
              "| Verdict | Above its floor? |",
              "| --- | --- | :---: | ---: | ---: | ---: | :---: | :---: |"]
        for r in floor["increment_arm"]["comparisons"][:12]:
            above = ("yes" if (r["mde_over_observed"] or 99) < 1 else "**no**")
            L.append(
                f"| `{r['signal']}` | {r['outcome']} | {r['phase']} "
                f"| {_f(r['observed_increment'])} | {_plain(r['mde'], 4)} "
                f"| {_plain(r['mde_over_observed'], 2)}× | {r['verdict']} "
                f"| {above} |")
        detectable = sum(1 for r in floor["increment_arm"]["comparisons"]
                         if r["detectable_at_materiality_threshold"])
        total = len(floor["increment_arm"]["comparisons"])
        L += ["", f"**§17.1's materiality line of 0.01 is below the detection "
              f"floor for {total - detectable} of {total} comparisons.** The "
              f"pre-registered rule is a sign test on folds rather than a "
              f"magnitude test, so it can and does award PASS to effects this "
              f"design could not have distinguished from zero. That is a "
              f"critique of the pre-registration, and only a power calculation "
              f"surfaces it.", ""]

    if gap:
        contrast = gap["population_contrast"]
        first, rest = contrast["first_season"], contrast["not_first_season"]
        L += ["### 6.2 The first-season coverage gap (Part 2)", "",
              f"**{contrast['reading']}**", "",
              "| | First season | Every other season |",
              "| --- | ---: | ---: |",
              f"| Rows in the scored folds | {first['n']} | {rest['n']} |",
              f"| Mean age | {_plain(first.get('mean_age'), 2)} "
              f"| {_plain(rest.get('mean_age'), 2)} |",
              f"| Mean compensation | ${first.get('mean_compensation', 0):,.0f} "
              f"| ${rest.get('mean_compensation', 0):,.0f} |",
              f"| Mean log market-value growth | "
              f"**{_f(first.get('obs_log_mv_growth_mean'), 3)}** "
              f"| **{_f(rest.get('obs_log_mv_growth_mean'), 3)}** |",
              f"| Breakout rate | **{_plain(first.get('target_mv_doubled_t2_mean'))}** "
              f"| **{_plain(rest.get('target_mv_doubled_t2_mean'))}** |",
              f"| Fee-bearing sale rate | "
              f"{_plain(first.get('target_any_fee_transfer_t2_mean'))} "
              f"| {_plain(rest.get('target_any_fee_transfer_t2_mean'))} |",
              "",
              "| Signal | Covers first season | Covers the rest | "
              "Level variant coherent? |",
              "| --- | ---: | ---: | :---: |"]
        for row in gap["coverage_by_signal"]:
            L.append(f"| `{row['signal']}` "
                     f"| **{100 * row['coverage_first_season']:.0f}%** "
                     f"| {100 * row['coverage_not_first_season']:.0f}% "
                     f"| {'yes' if row['level_variant_coherent'] else 'no'} |")
        L.append("")
        for name, reason in gap.get("not_closed", {}).items():
            L.append(f"- **`{name}` — no variant built.** {reason}")
        L.append("")

        for signal, block in gap.get("stratified_nested_tests", {}).items():
            L += [f"**`{signal}` by stratum** — same apparatus, same "
                  "`price_and_age` baseline, same thresholds; only the "
                  "population changes.", "",
                  "| Stratum | Outcome | Increment | Folds + | Verdict | Direction "
                  "| Detection floor |",
                  "| --- | --- | ---: | :---: | :---: | :---: | --- |"]
            for stratum, result in block.items():
                if not result.get("usable"):
                    L.append(f"| {stratum} | — | — | — | — | — "
                             f"| _{result['reason']}_ |")
                    continue
                for outcome, r in result["by_outcome"].items():
                    status = (f"{r['detection_floor']:.4f}"
                              if r["detection_floor"] is not None
                              else "**not computable**")
                    L.append(
                        f"| {stratum} | {outcome} | **{_f(r['increment'])}** "
                        f"| {r['folds_positive']}/{r['folds_scored']} "
                        f"| {r['verdict']} | {r['direction'] or '—'} | {status} |")
            L.append("")
            reading = gap.get("stratified_reading", {}).get(signal, {})
            if reading.get("reading"):
                L += [f"**{reading['reading']}**", ""]

        L += [f"**What remains uncovered.** {gap['what_remains_uncovered']}", ""]
    return L


def render(signal: dict, bt: dict, op: dict, rb: dict,
           growth: dict | None = None,
           panel_summary: dict | None = None,
           floor: dict | None = None,
           gap: dict | None = None) -> str:
    L = [
        "# Phase 6 — Business Evaluation, Undervaluation Signal, Opportunity Score",
        "",
        f"Generated: {signal['generated_at']}",
        "",
        "**Gate question: does the signal add information beyond \"pick cheap "
        "players\"?**",
        "",
        "Every figure here is out-of-sample. Models are fitted on seasons "
        "strictly before the row's own and predict on the whole eligible "
        "population of the test season, not on the labelled subset — because a "
        "club at the prediction date cannot filter on an outcome two years "
        "away, and whether an outcome later gets recorded is correlated with "
        "the outcome itself.",
        "",
        "Verdicts are the ones pre-registered in METHODOLOGY §17, before any of "
        "this code existed. Where a diagnostic was added afterwards it is "
        "labelled post-hoc in its own heading.",
        "",
        "---",
        "",
    ]
    L += signal_section(signal) + ["---", ""]
    L += backtest_section(bt) + ["---", ""]
    L += opportunity_section(op) + ["---", ""]
    L += robustness_section(rb)
    if growth or any(c.get("phase") == "6b" for c in signal["comparisons"]):
        L += ["---", ""] + exploration_section(signal, growth, panel_summary)
    if floor or gap:
        L += ["---", ""] + detection_and_coverage_section(floor, gap)
    L += [
        "---",
        "",
        "Reproduce with `python -m src.evaluation.oos`, "
        "`python -m src.evaluation.undervaluation`, "
        "`python -m src.evaluation.opportunity`, "
        "`python -m src.evaluation.backtest`, "
        "`python -m src.evaluation.robustness` and "
        "`python -m src.evaluation.report`. Nothing in this document is "
        "transcribed by hand.",
        "",
    ]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    reports = cfg.path("reports")

    def read(name: str) -> dict:
        path = reports / name
        if not path.exists():
            raise SystemExit(f"{name} missing -- run the Phase 6 modules first")
        return json.loads(path.read_text(encoding="utf-8"))

    def optional(path):
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    out = reports / "business_evaluation.md"
    out.write_text(render(read("undervaluation_signal.json"),
                          read("backtest.json"),
                          read("opportunity_score.json"),
                          read("robustness.json"),
                          optional(reports / "growth_target.json"),
                          optional(cfg.path("processed") / "_oos_summary.json"),
                          optional(reports / "detection_floor.json"),
                          optional(reports / "coverage_gap.json")),
                   encoding="utf-8")
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
