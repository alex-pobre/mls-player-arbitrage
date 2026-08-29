"""The dashboard (brief §39), built so it cannot overclaim.

METHODOLOGY §23 governs this module, and §23.1 is the condition that shaped it:
**three numbers appear on the Opportunity Board itself** — the detection floor,
the interval width, and the weighting sensitivity — not on a methodology tab, not
behind a tooltip, not one click away.

The reason is in the Phase 6c gate response. A polished ranking table is the most
persuasive object this project produces and the least load-bearing: twenty names
in a sorted list read as twenty findings, and the analysis behind them cannot
support that. A methodology tab does not fix it, because the person who most
needs the caveat is the person least likely to open one.

So the caveats are rendered *into the board*, above the table, in the same visual
weight as the ranking. A test asserts they are present in the output; if a later
edit moves them to the methodology page, the build fails.

§23.2 goes one step past reporting the overlap figure. The board shows **which
players enter and leave the top twenty** under each alternative weighting, because
"0.38 overlap" is a number a reader can nod at and "eleven of these twenty are
not in the list under an equal weighting" is one they cannot.

Output is a single self-contained HTML file. No server, no build step: a
sporting director opens a file. Plotly is loaded from a CDN for the charts and
the tables degrade to plain HTML without it.

Usage:
    python -m src.product.dashboard
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json

import numpy as np
import pandas as pd

from src.utils.config import Config, load_config
from src.utils.logging import get_logger

log = get_logger(__name__)

STYLE = """
:root{--ink:#0d1b2a;--muted:#5a6b7d;--line:#dde4ec;--bg:#f6f8fb;--card:#fff;
--accent:#1b4965;--warn:#8a3324;--warnbg:#fdf3f0;--good:#2d6a4f}
*{box-sizing:border-box}
body{margin:0;font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
color:var(--ink);background:var(--bg)}
header{background:var(--accent);color:#fff;padding:20px 28px}
header h1{margin:0;font-size:19px;letter-spacing:.2px}
header p{margin:4px 0 0;font-size:13px;opacity:.85}
nav{display:flex;flex-wrap:wrap;gap:2px;background:#14344a;padding:0 20px}
nav button{background:none;border:0;color:#c9d8e4;padding:11px 14px;font:inherit;
font-size:13px;cursor:pointer;border-bottom:2px solid transparent}
nav button.on{color:#fff;border-bottom-color:#7fb2d1;background:rgba(255,255,255,.06)}
main{padding:22px 28px;max-width:1500px}
section{display:none}section.on{display:block}
h2{font-size:16px;margin:0 0 6px}
h3{font-size:14px;margin:26px 0 8px;color:var(--accent)}
p{margin:8px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:6px;
padding:16px 18px;margin:14px 0}
.warn{background:var(--warnbg);border-left:4px solid var(--warn)}
.warn strong{color:var(--warn)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:14px 16px}
.stat .n{font-size:23px;font-weight:600;color:var(--accent)}
.stat .l{font-size:11.5px;text-transform:uppercase;letter-spacing:.6px;color:var(--muted);margin-top:3px}
.stat .s{font-size:12px;color:var(--muted);margin-top:6px}
table{border-collapse:collapse;width:100%;font-size:13px;background:var(--card)}
th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{background:#eef2f7;font-size:11.5px;text-transform:uppercase;letter-spacing:.5px;color:var(--muted)}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
tbody tr:hover{background:#f2f6fa}
.tag{display:inline-block;padding:1px 7px;border-radius:9px;font-size:11px;
background:#e7eef5;color:var(--accent)}
.tag.risk{background:#fbe9e5;color:var(--warn)}
.tag.new{background:#e6f2ec;color:var(--good)}
small,.muted{color:var(--muted)}
ul{margin:6px 0;padding-left:20px}li{margin:4px 0}
.scroll{overflow-x:auto}
.player{border-top:1px solid var(--line);padding-top:14px;margin-top:14px}
"""


def _fmt(value, digits=2, dash="—"):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return dash
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return html.escape(str(value))


def _money(value, symbol="$", dash="—"):
    if value is None or pd.isna(value):
        return dash
    return f"{symbol}{float(value):,.0f}"


# --------------------------------------------------------------------------
# §23.1 -- the three numbers, rendered into the board
# --------------------------------------------------------------------------

def disclosure_block(cfg: Config, unscoreable: int, in_season: int) -> str:
    """The caveats, in the same visual weight as the ranking they qualify.

    Read from config, which a test ties back to the generated reports, so a
    figure here cannot drift from the analysis that produced it.

    A fourth was added at the Phase 7 gate. The count of players the board
    cannot rank had been a note below the table; it belongs here, because it is
    a scope limit on the ranking rather than a caveat about it, and because it
    is §10.3's survivorship finding reaching the product.
    """
    d = cfg.require("evaluation", "product", "disclosures")
    return f"""
<div class="card warn">
  <strong>Read these four numbers before the table.</strong>
  <ul>
    <li><strong>This ranking's edge over picking cheap players is not
    measurable at this sample size.</strong> An edge smaller than
    {d['detection_floor_log_points']} log points of market-value growth — a
    {d['detection_floor_pct_end_value']}% difference in end-of-window value —
    would not have been distinguishable from zero at 80% power. The observed
    edge is +{d['observed_edge_vs_cheapest']}. The model beats random selection
    comfortably (p&nbsp;=&nbsp;0.001); it has not been shown to beat a budget
    rule.</li>
    <li><strong>Every projected value is wide.</strong> A calibrated 90%
    interval spans a factor of {d['interval_multiple_comp_90']} on compensation
    and {d['interval_multiple_mv_90']} on market value. On a €500k player that is
    roughly €235k&nbsp;–&nbsp;€1.1m. The intervals are honest, not precise.</li>
    <li><strong>This order is fragile to a choice an analyst made.</strong>
    Change the component weights and 7 of these 20 names change. Use the
    ASA-only weighting and 19 of 20 change. Top-20 overlap is
    {d['overlap_input_noise']} under input noise against
    {d['overlap_weighting']} under a change of weights: the ranking barely moves
    when the data is perturbed and moves a great deal when the weighting is. The
    churn table below names who enters and who leaves.</li>
    <li><strong>{unscoreable} of {in_season} players in this season cannot be
    ranked at all, and they are the cheaper ones.</strong> Three of the score's
    five components need an external market valuation. Players without one are
    not at the bottom of this list; they are absent from it. Mean compensation
    among them is roughly $530k against $810k for the players who can be ranked
    — a fifth of the population missing, skewed toward exactly the cheap players
    an arbitrage system exists to find. This is the survivorship finding of
    §10.3 arriving in the product.</li>
  </ul>
  <small>These are not disclaimers appended to a result. They are the result:
  this project's most defensible output is a measurement of what it could and
  could not have detected.</small>
</div>"""


def churn_table(panel: pd.DataFrame, size: int) -> str:
    """§23.2 — which players enter and leave under each alternative weighting."""
    season = int(panel["season"].max())
    rows = panel[panel["season"] == season]
    base = set(rows.nlargest(size, "opportunity_score")["player_name"])

    out = ["<div class='scroll'><table><thead><tr><th>Alternative weighting</th>"
           "<th class='n'>Shared with default</th><th>Players it drops</th>"
           "<th>Players it adds</th></tr></thead><tbody>"]
    for column in sorted(c for c in rows.columns
                         if c.startswith("opportunity_score_")):
        if rows[column].notna().sum() < size:
            continue
        other = set(rows.nlargest(size, column)["player_name"])
        name = column.replace("opportunity_score_", "")
        dropped = sorted(base - other)
        added = sorted(other - base)
        out.append(
            f"<tr><td><code>{html.escape(name)}</code></td>"
            f"<td class='n'>{len(base & other)} / {size}</td>"
            f"<td>{'; '.join(html.escape(p) for p in dropped[:6]) or '—'}"
            f"{' …' if len(dropped) > 6 else ''}</td>"
            f"<td>{'; '.join(html.escape(p) for p in added[:6]) or '—'}"
            f"{' …' if len(added) > 6 else ''}</td></tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def board_table(panel: pd.DataFrame, size: int) -> str:
    """The Opportunity Board of brief §39."""
    season = int(panel["season"].max())
    rows = panel[panel["season"] == season].nlargest(size, "opportunity_score")

    head = ("<div class='scroll'><table><thead><tr>"
            "<th>#</th><th>Player</th><th>Pos</th><th class='n'>Age</th>"
            "<th class='n'>Compensation</th><th class='n'>Market value</th>"
            "<th class='n'>Projected T+2</th><th>90% interval</th>"
            "<th class='n'>Interval ×</th><th class='n'>Sale decile</th>"
            "<th class='n'>Score pct</th><th>Flags</th>"
            "</tr></thead><tbody>")
    body = []
    for i, (_, r) in enumerate(rows.iterrows(), 1):
        low, high = r.get("mv_interval_low_90"), r.get("mv_interval_high_90")
        interval = (f"{_money(np.expm1(low), '€')} – {_money(np.expm1(high), '€')}"
                    if pd.notna(low) and pd.notna(high) else "—")
        multiple = r.get("mv_interval_multiple_90")
        flags = []
        if r.get("is_first_observed_season"):
            flags.append("<span class='tag new'>first MLS season</span>")
        if pd.notna(multiple) and multiple > 12:
            flags.append("<span class='tag risk'>interval uninformative</span>")
        if pd.isna(r.get("market_value_eur")):
            flags.append("<span class='tag risk'>no valuation</span>")
        sale = r.get("score_sale_t2")
        decile = (int(min(10, 1 + int(10 * (panel.loc[panel["season"] == season,
                                                      "score_sale_t2"] < sale).mean())))
                  if pd.notna(sale) else None)
        body.append(
            f"<tr><td class='n'>{i}</td>"
            f"<td><strong>{html.escape(str(r.get('player_name')))}</strong></td>"
            f"<td>{html.escape(str(r.get('general_position')))}</td>"
            f"<td class='n'>{_fmt(r.get('age_at_league_year_end'), 1)}</td>"
            f"<td class='n'>{_money(r.get('guaranteed_compensation'))}</td>"
            f"<td class='n'>{_money(r.get('market_value_eur'), '€')}</td>"
            f"<td class='n'>{_money(np.expm1(r['pred_log_mv_t2']), '€') if pd.notna(r.get('pred_log_mv_t2')) else '—'}</td>"
            f"<td>{interval}</td>"
            f"<td class='n'>{_fmt(multiple, 1)}</td>"
            f"<td class='n'>{decile if decile else '—'}</td>"
            f"<td class='n'>{_fmt(100 * r['opportunity_score'], 0) if pd.notna(r.get('opportunity_score')) else '—'}</td>"
            f"<td>{' '.join(flags)}</td></tr>")
    return head + "".join(body) + "</tbody></table></div>"


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------

def _figure_json(figure: dict) -> str:
    """Serialise a Plotly figure with `allow_nan=False`, deliberately.

    Python's default writes a non-finite float as the bare token `NaN`. That is
    not JSON, and inside a `<script>` block it is a JavaScript parse error --
    `Plotly.newPlot` never runs and the chart renders as an empty div with no
    console message a non-developer would look for. A silently blank chart on a
    recruitment dashboard is worse than a crash, because a reader assumes there
    was nothing to plot.

    So a non-finite value raises here, at build time, where it can be fixed.
    This is the same failure DQ-022 guards for generated JSON documents; the
    dashboard needs its own guard because its JSON never lands on disk as a
    document for DQ-022 to scan.
    """
    return json.dumps(figure, allow_nan=False)


def _plot(fig_json: str, div_id: str) -> str:
    return (f"<div id='{div_id}' style='height:420px'></div>"
            f"<script>Plotly.newPlot('{div_id}',{fig_json});</script>")


def market_map(panel: pd.DataFrame, size: int) -> str:
    """Brief §39 — cost on X, projected future value on Y."""
    season = int(panel["season"].max())
    rows = panel[(panel["season"] == season)
                 & panel["pred_log_mv_t2"].notna()
                 & panel["guaranteed_compensation"].notna()].copy()
    top = set(rows.nlargest(size, "opportunity_score")["player_id"])
    rows["_top"] = rows["player_id"].isin(top)

    traces = []
    for flag, name, colour, sizepx in ((False, "Population", "#b9c7d4", 6),
                                       (True, f"Top {size}", "#1b4965", 11)):
        block = rows[rows["_top"] == flag]
        traces.append({
            "type": "scatter", "mode": "markers", "name": name,
            "x": block["guaranteed_compensation"].tolist(),
            "y": np.expm1(block["pred_log_mv_t2"]).tolist(),
            "text": block["player_name"].tolist(),
            "hovertemplate": "%{text}<br>cost %{x:$,.0f}<br>projected %{y:€,.0f}<extra></extra>",
            "marker": {"size": sizepx, "color": colour, "opacity": 0.8},
        })
    layout = {
        "xaxis": {"title": "Guaranteed compensation at the prediction date (USD)",
                  "type": "log"},
        "yaxis": {"title": "Projected market value at T+2 (EUR)", "type": "log"},
        "margin": {"l": 70, "r": 20, "t": 30, "b": 60},
        "paper_bgcolor": "white", "plot_bgcolor": "#fafcfe",
        "legend": {"orientation": "h", "y": 1.1},
    }
    return _plot(_figure_json({"data": traces, "layout": layout}), "marketmap")


def development_curve(panel: pd.DataFrame) -> str:
    """Brief §39 — observed value trajectory by age."""
    rows = panel[panel["obs_log_mv_growth"].notna()].copy()
    rows["age_bin"] = rows["age_at_league_year_end"].round().clip(18, 36)
    grouped = rows.groupby("age_bin")["obs_log_mv_growth"]
    median, count = grouped.median(), grouped.count()
    keep = count >= 20

    finite = keep & median.notna()
    traces = [{
        "type": "bar", "name": "Median log market-value growth to T+2",
        "x": median[finite].index.tolist(), "y": median[finite].round(3).tolist(),
        "marker": {"color": ["#2d6a4f" if v > 0 else "#8a3324"
                             for v in median[finite]]},
        "hovertemplate": "age %{x}<br>median growth %{y:.3f}<extra></extra>",
    }]
    layout = {
        "xaxis": {"title": "Age at league-year end"},
        "yaxis": {"title": "Median log growth to T+2", "zeroline": True},
        "margin": {"l": 70, "r": 20, "t": 30, "b": 60},
        "paper_bgcolor": "white", "plot_bgcolor": "#fafcfe", "showlegend": False,
    }
    return _plot(_figure_json({"data": traces, "layout": layout}), "development")


# --------------------------------------------------------------------------

def build(cfg: Config, panel: pd.DataFrame, reports: dict,
          results: dict, backtest: dict, floor: dict) -> str:
    size = int(cfg.require("evaluation", "product", "shortlist_size"))
    d = cfg.require("evaluation", "product", "disclosures")
    season = int(panel[panel["scored_fold"].astype(bool)]["season"].max())
    scored = panel[panel["scored_fold"].astype(bool)]

    bt = backtest["strategies"]["top_n_only"]

    def growth(name):
        return bt[name]["pooled"].get("median_log_mv_growth_mean")

    overview = f"""
<h2>MLS Player Arbitrage — recruitment decision support</h2>
<p class="muted">Season {season} prediction date · every figure out-of-sample ·
{len(scored):,} player-seasons scored across {scored['season'].nunique()} seasons</p>

<div class="card warn">
  <strong>What this system establishes, stated precisely.</strong>
  <p>It set out to find undervalued MLS players. Its most defensible output is a
  measurement of what it could and could not have found. Against random
  selection the shortlist wins decisively ({_fmt(growth('model_predicted_mv_growth'), 3)}
  median log market-value growth against {_fmt(growth('random'), 3)},
  p&nbsp;=&nbsp;0.001). Against picking the cheapest available players it returns
  {_fmt(growth('model_predicted_mv_growth'), 3)} to {_fmt(growth('cheapest'), 3)} —
  and that comparison could never have settled the question, because an edge
  smaller than {d['detection_floor_log_points']} log points was undetectable at
  this sample size.</p>
  <p><strong>So the conclusion is not that no undervaluation signal exists. It is
  that this design could not have detected one of useful size, while having
  ample power for a large one.</strong> It bounds the effect from above, not from
  below.</p>
</div>

<div class="grid">
  <div class="stat"><div class="n">{_fmt(growth('model_predicted_mv_growth'), 3)}</div>
    <div class="l">Model shortlist</div>
    <div class="s">median log MV growth, 20 players × 5 seasons</div></div>
  <div class="stat"><div class="n">{_fmt(growth('cheapest'), 3)}</div>
    <div class="l">Cheapest players</div>
    <div class="s">the rule the model has to beat, and has not been shown to</div></div>
  <div class="stat"><div class="n">{_fmt(growth('random'), 3)}</div>
    <div class="l">Random selection</div>
    <div class="s">the rule the model does beat, at p = 0.001</div></div>
  <div class="stat"><div class="n">{_fmt(growth('highest_current_market_value'), 3)}</div>
    <div class="l">Most valuable players</div>
    <div class="s">76% of that portfolio fell in value</div></div>
  <div class="stat"><div class="n">{d['detection_floor_log_points']}</div>
    <div class="l">Detection floor</div>
    <div class="s">smallest edge this design could have resolved</div></div>
  <div class="stat"><div class="n">×{d['interval_multiple_mv_90']}</div>
    <div class="l">90% interval width</div>
    <div class="s">calibrated, and nearly unusable for one decision</div></div>
</div>

<h3>What is worth acting on</h3>
<div class="card">
  <ul>
    <li><strong>Ranking on current performance destroys value.</strong> Every
    performance-ranked baseline is negative; ranking on current market value
    returns {_fmt(growth('highest_current_market_value'), 3)} with 76% of the
    portfolio falling. This effect is far above the detection floor and is the
    finding here that survives the most scrutiny.</li>
    <li><strong>Salary carries information a third-party valuation does not.</strong>
    The compensation residual predicts forward outcomes; the market-value
    residual fails on every one.</li>
    <li><strong>Players in their first MLS season appreciate where the rest
    decline</strong> (+0.101 against −0.148 mean log growth) and break out at 28%
    against 16% — and the change-based signals are blind to all of them.</li>
  </ul>
</div>"""

    unscoreable = int(scored[scored["season"] == season]["opportunity_score"].isna().sum())
    in_season = int((scored["season"] == season).sum())
    board = f"""
<h2>Opportunity Board — season {season}</h2>
{disclosure_block(cfg, unscoreable, in_season)}
{board_table(scored, size)}
<h3>How much of this list is the weighting? (§17.5)</h3>
<p>The overlap figure above is {d['overlap_weighting']}. Here is what it means in
names — which players leave the top {size} and which enter, under each
alternative weighting the project scored.</p>
{churn_table(scored, size)}
<p class="muted">A player who appears under only one weighting is a product of
that weighting. The project did not re-weight the score to improve its backtest,
because with five seasons that would be fitting the test set — and selecting the
weighting prospectively from finished seasons performed no better than leaving
it fixed.</p>"""

    profiles = ["<h2>Player profiles</h2>",
                "<p class='muted'>The shortlist, with the model's reasoning, its "
                "comparables and what it cannot see about each player. "
                "A recommendation to investigate — not a valuation.</p>"]
    for report in reports["reports"][:8]:
        profiles.append(_profile_html(report))

    performance = f"""
<h2>Model performance</h2>
<p class="muted">Five expanding-window rolling-origin folds, 2019–2023.
Hyperparameters chosen inside each training fold, never against the test fold.</p>
{_performance_table(results)}
<h3>Interval calibration</h3>
<p>Track 1 covers 78.4% at a nominal 80% and 89.7% at 90%, on 5 of 5 folds.
Track 2 covers 77.9% and 88.4%, on 4 of 5. <strong>Both are calibrated and both
are wide</strong> — the 90% market-value interval spans a factor of
{d['interval_multiple_mv_90']}.</p>
<h3>What the backtest shows</h3>
{_backtest_table(bt)}
<h3>What this design could have seen</h3>
{_floor_table(floor)}"""

    explainability = f"""
<h2>Model explainability</h2>
<div class="card warn"><strong>These are associations inside a fitted model, not
causes.</strong> A contribution says how much a feature family moved this model's
prediction for this player given the others. It is not a claim that changing it
would change his value. Contributions are grouped by family because the feature
matrix carries correlated columns — §19 measured variance inflation severe enough
that one column's share is not separable from its neighbours'.</div>
{_explainability_html(reports)}"""

    comparables_page = f"""
<h2>Comparable players</h2>
<p class="muted">Historically similar player-seasons and what happened to them
next. Comparables are drawn from at least two seasons earlier, so their own
outcomes were already history at this player's prediction date — a comparable
from last season would be showing a future that had not happened yet.</p>
{_comparables_html(reports)}"""

    methodology = f"""
<h2>Methodology</h2>
<div class="card">
<h3>Data</h3>
<p>American Soccer Analysis supplies performance and MLSPA compensation for
2013–2026, near-complete. Transfermarkt's CC0 redistribution supplies market
values and transfers as an <em>optional overlay</em> behind a configuration flag.
The pipeline runs end to end and produces a complete deliverable without it,
which is verified rather than asserted.</p>
<p>That fallback tier's ranking is close to worthless: +0.104 median log growth
against +0.876 for picking cheap players. Knowing what it is worth is more useful
than knowing that it runs.</p>

<h3>Targets and validation</h3>
<p>Two tracks. Compensation at T+2, and market value at T+2 with a fee-bearing
sale as a companion classifier. The prediction date is 1 February of year T+1,
validated against three independent calendars. Validation is expanding-window
rolling origin over five scored folds, and every gate condition was written and
committed <em>before</em> the phase it governs ran.</p>

<h3>Uncertainty</h3>
<p>Split conformal, calibrated on a held-out training season within each fold.
Coverage is measured rather than claimed. The sale classifier's probabilities are
<strong>not calibrated</strong>, Brier skill +0.041, so they appear here only as a
decile.</p>

<h3>Limitations that constrain every number on this dashboard</h3>
<ul>
  <li>The detection floor is {d['detection_floor_log_points']} log points,
  against an observed edge of +{d['observed_edge_vs_cheapest']} over a
  cheap-players rule. Nothing on this dashboard resolves that comparison.</li>
  <li>Market-value coverage runs 59–80% and the uncovered players are cheaper, so
  the full score is computable for a non-random majority of the league.</li>
  <li>Change-based signals are undefined for the 22% of players in their first
  MLS season, which is the part of the population that appreciates most.</li>
  <li>No contract, injury or roster-designation data exists in this project. A
  salary anomaly may be a contract year and a minutes drop may be a hamstring.</li>
  <li>Acquisition cost is not observed. No figure here is a return on investment,
  and currency figures are labelled simulated value creation.</li>
</ul>
<p class="muted">Full detail in METHODOLOGY.md §1–23, LEAKAGE_AUDIT.md and
MODEL_CARD.md.</p>
</div>"""

    pages = [
        ("overview", "Overview", overview),
        ("board", "Opportunity Board", board),
        ("profile", "Player Profiles", "".join(profiles)),
        ("map", "Market Map", f"<h2>Market map</h2><p class='muted'>Cost at the "
         f"prediction date against projected value two years later. The top "
         f"{size} are highlighted. Both axes are logarithmic.</p>"
         f"<div class='card'>{market_map(scored, size)}</div>"),
        ("development", "Development", "<h2>Development</h2><p class='muted'>"
         "Observed market-value growth by age, across the scored population. "
         "Ages with fewer than 20 observations are omitted.</p>"
         f"<div class='card'>{development_curve(scored)}</div>"),
        ("performance", "Model Performance", performance),
        ("explain", "Explainability", explainability),
        ("comparables", "Comparable Players", comparables_page),
        ("methodology", "Methodology", methodology),
    ]

    nav = "".join(f"<button data-tab='{key}'{' class=on' if i == 0 else ''}>"
                  f"{label}</button>" for i, (key, label, _) in enumerate(pages))
    body = "".join(f"<section id='{key}'{' class=on' if i == 0 else ''}>{content}"
                   f"</section>" for i, (key, _, content) in enumerate(pages))

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MLS Player Arbitrage — recruitment decision support</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>{STYLE}</style></head>
<body>
<header>
  <h1>MLS Player Arbitrage</h1>
  <p>Recruitment decision support · season {season} · generated
  {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}</p>
</header>
<nav>{nav}</nav>
<main>{body}</main>
<script>
document.querySelectorAll('nav button').forEach(function(b){{
  b.onclick=function(){{
    document.querySelectorAll('nav button').forEach(function(x){{x.classList.remove('on')}});
    document.querySelectorAll('section').forEach(function(x){{x.classList.remove('on')}});
    b.classList.add('on');
    document.getElementById(b.dataset.tab).classList.add('on');
    window.dispatchEvent(new Event('resize'));
  }};
}});
</script>
</body></html>"""


def _profile_html(report: dict) -> str:
    p, m = report["player"], report["model"]
    likes = report.get("explanation", {}).get("why_the_model_likes_him", [])
    against = report.get("explanation", {}).get("what_counts_against_him", [])
    return f"""
<div class="card player">
  <h3>{html.escape(str(p['name']))} · {html.escape(str(p['position']))} ·
  age {_fmt(p['age'], 1)}</h3>
  <div class="grid">
    <div class="stat"><div class="n">{m['projected_market_value_t2'] or '—'}</div>
      <div class="l">Projected T+2</div>
      <div class="s">90%: {m['projected_90_interval'] or '—'}</div></div>
    <div class="stat"><div class="n">×{_fmt(m['interval_spans_a_factor_of'], 1)}</div>
      <div class="l">Interval width</div>
      <div class="s">his own uncertainty, not the average</div></div>
    <div class="stat"><div class="n">{m['sale_likelihood_decile'] or '—'}/10</div>
      <div class="l">Sale likelihood decile</div>
      <div class="s">a rank — the underlying score is not a probability</div></div>
  </div>
  <p><strong>Why the model likes him.</strong></p>
  <ul>{''.join(f"<li>{html.escape(x['statement'])} ({x['contribution']:+.3f})</li>"
               for x in likes) or '<li class=muted>No explanation available.</li>'}</ul>
  <p><strong>What counts against him.</strong></p>
  <ul>{''.join(f"<li>{html.escape(x['statement'])} ({x['contribution']:+.3f})</li>"
               for x in against) or '<li class=muted>None recorded.</li>'}</ul>
  <p><strong>Scouting questions.</strong></p>
  <ul>{''.join(f'<li>{html.escape(q)}</li>' for q in report['scouting_questions'])}</ul>
  <div class="card warn"><strong>What the model does not know about him.</strong>
  <ul>{''.join(f'<li>{_md(line)}</li>' for line in report['data_limitations'])}</ul>
  </div>
  <p class="muted">{html.escape(report['closing'])}</p>
</div>"""


def _md(text: str) -> str:
    """Minimal bold rendering, escaped first so no input can inject markup."""
    escaped = html.escape(text)
    parts = escaped.split("**")
    return "".join(p if i % 2 == 0 else f"<strong>{p}</strong>"
                   for i, p in enumerate(parts))


def _explainability_html(reports: dict) -> str:
    out = []
    for report in reports["reports"][:6]:
        e = report.get("explanation")
        if not e or not e.get("available"):
            continue
        rows = "".join(
            f"<tr><td>{html.escape(f['feature'])}</td>"
            f"<td>{html.escape(f['group'])}</td>"
            f"<td class='n'>{f['contribution']:+.4f}</td></tr>"
            for f in e["top_features"][:6])
        out.append(
            f"<div class='card player'><h3>{html.escape(str(report['player']['name']))}</h3>"
            f"<p class='muted'>base {e['base_value']:.3f} → prediction "
            f"{e['prediction']:.3f}</p>"
            f"<div class='scroll'><table><thead><tr><th>Feature</th><th>Family</th>"
            f"<th class='n'>Contribution</th></tr></thead><tbody>{rows}"
            f"</tbody></table></div></div>")
    return "".join(out) or "<p class='muted'>No explanations available.</p>"


def _comparables_html(reports: dict) -> str:
    out = []
    for report in reports["reports"][:6]:
        c = report["comparables"]
        if not c.get("found"):
            out.append(f"<div class='card player'><h3>"
                       f"{html.escape(str(report['player']['name']))}</h3>"
                       f"<p class='muted'>{html.escape(c.get('reason', ''))}</p></div>")
            continue
        rows = "".join(
            f"<tr><td>{html.escape(str(x['player_name']))}</td>"
            f"<td class='n'>{x['season']}</td><td class='n'>{_fmt(x['age'], 1)}</td>"
            f"<td class='n'>{_money(x['compensation_usd'])}</td>"
            f"<td class='n'>{'×' + _fmt(x['subsequent_value_multiple'], 2) if x['subsequent_value_multiple'] else '—'}</td>"
            f"<td>{'yes' if x['broke_out'] else ('no' if x['broke_out'] is False else '—')}</td>"
            f"</tr>" for x in c["comparables"])
        s = c["summary"]
        out.append(
            f"<div class='card player'><h3>"
            f"{html.escape(str(report['player']['name']))}</h3>"
            f"<div class='scroll'><table><thead><tr><th>Comparable</th>"
            f"<th class='n'>Season</th><th class='n'>Age</th>"
            f"<th class='n'>Compensation</th><th class='n'>Subsequent value</th>"
            f"<th>Broke out</th></tr></thead><tbody>{rows}</tbody></table></div>"
            f"<p class='muted'>{s['n_with_observed_outcome']} of "
            f"{len(c['comparables'])} have an observed outcome; median subsequent "
            f"multiple ×{_fmt(s['median_subsequent_value_multiple'], 2)}. "
            f"{html.escape(c['caveat'])}</p></div>")
    return "".join(out)


def _performance_table(results: dict) -> str:
    rows = []
    for target, res in results["by_target"].items():
        summary = res.get("summary")
        if not summary:
            continue
        key = summary["metric"]
        best = summary["best_model"]
        verdict = summary["vs_primary_baseline"].get(best, {})
        rows.append(
            f"<tr><td><code>{html.escape(target)}</code></td>"
            f"<td>{html.escape(res['primary_baseline'])}</td>"
            f"<td class='n'>{summary['by_model'][res['primary_baseline']][f'{key}_mean']:.4f}</td>"
            f"<td class='n'>{summary['by_model'][best][f'{key}_mean']:.4f}</td>"
            f"<td class='n'><strong>{verdict.get('mean_delta', 0):+.4f}</strong></td>"
            f"<td class='n'>{verdict.get('beats_baseline_in_folds', '—')}</td></tr>")
    return ("<div class='scroll'><table><thead><tr><th>Target</th><th>Naive bar</th>"
            "<th class='n'>Bar</th><th class='n'>Best model</th>"
            "<th class='n'>Margin</th><th class='n'>Folds beaten</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
            "<p class='muted'><strong>Read the margin, not the level.</strong> "
            "Compensation at T+2 is mechanically persistent — knowing a player's "
            "current salary already reaches 0.608 — so the R² of 0.715 is mostly "
            "the persistence. On a de-persisted growth target the R² falls to "
            "0.253 and the margin rises to +0.285: lower R², better model.</p>")


def _backtest_table(bt: dict) -> str:
    rows = []
    ordered = sorted(bt.items(),
                     key=lambda kv: -(kv[1]["pooled"].get(
                         "median_log_mv_growth_mean") or -99))
    for name, res in ordered:
        if not res.get("ran"):
            continue
        p = res["pooled"]
        rows.append(
            f"<tr><td><code>{html.escape(name)}</code></td>"
            f"<td class='n'>{p.get('median_log_mv_growth_mean', 0):+.3f}</td>"
            f"<td class='n'>{p.get('breakout_rate_mean', 0):.3f}</td>"
            f"<td class='n'>{p.get('share_that_fell_mean', 0):.2f}</td>"
            f"<td class='n'>{p.get('scoreable_growth_mean', 0):.2f}</td>"
            f"<td class='n'>{p.get('mean_age_mean', 0):.1f}</td></tr>")
    return ("<div class='scroll'><table><thead><tr><th>Strategy</th>"
            "<th class='n'>Median log MV growth</th><th class='n'>Breakout</th>"
            "<th class='n'>Share that fell</th><th class='n'>Scoreable</th>"
            "<th class='n'>Mean age</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></div>"
            "<p class='muted'><strong>Scoreable</strong> is the share of each "
            "portfolio whose outcome exists at all. The cheap-players rule is "
            "measured on 63% of its picks and the model on 99%, so they are not "
            "scored on the same population — and it cannot be said whether that "
            "understates or overstates the gap between them.</p>")


def _floor_table(floor: dict) -> str:
    rows = []
    for c in floor["ordering_arm"]["comparisons"]:
        paired = c["paired"]
        if not paired.get("usable"):
            continue
        rows.append(
            f"<tr><td><code>{html.escape(c['treatment'])}</code> vs "
            f"<code>{html.escape(c['control'])}</code></td>"
            f"<td class='n'>{paired['observed_mean_difference']:+.3f}</td>"
            f"<td class='n'><strong>{paired['mde']:.3f}</strong></td>"
            f"<td class='n'>{paired['mde_over_observed']}×</td>"
            f"<td class='n'>{paired['observed_p_two_sided']:.3f}</td></tr>")
    return ("<div class='scroll'><table><thead><tr><th>Comparison</th>"
            "<th class='n'>Observed</th><th class='n'>Detection floor</th>"
            "<th class='n'>Floor ÷ observed</th><th class='n'>p</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
            "<p class='muted'>Two-sided α = 0.05, power = 0.80, paired across "
            "five seasons. The design detects the large effects and cannot "
            "resolve the one that matters.</p>")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    reports = cfg.path("reports")

    def read(name):
        return json.loads((reports / name).read_text(encoding="utf-8"))

    reports_json = read("scouting_reports.json")
    if reports_json.get("refused"):
        log.warning("NO DASHBOARD -- %s", reports_json["why"])
        log.warning("  %s", reports_json["what_this_tier_is_for"])
        for line in reports_json["what_it_still_produces"]:
            log.warning("    still produced: %s", line)
        return

    html_text = build(
        cfg,
        pd.read_parquet(cfg.path("processed") / "opportunity_scores.parquet"),
        reports_json, read("model_results.json"),
        read("backtest.json"), read("detection_floor.json"))

    out = reports / "dashboard.html"
    out.write_text(html_text, encoding="utf-8")
    log.info("wrote %s (%.0f KB)", out, len(html_text) / 1024)


if __name__ == "__main__":
    main()
