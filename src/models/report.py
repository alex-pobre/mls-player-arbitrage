"""Render the Phase 5 results into a document a reviewer can argue with.

Two rules govern the layout, and both come from METHODOLOGY §15.

**Label coverage sits in the same row as every metric.** §15.2 requires
adjacency, not proximity: a reader must not be able to look at the fold trend
without the coverage trend in view, and putting them in separate tables is how a
coverage artefact becomes a modelling claim. Every per-fold table here therefore
carries a coverage column, and there is no version of this report that omits it.

**A model that does not clear the pre-registered bar is shown not clearing it.**
§15.1 makes beating the naive baseline a condition rather than a hope. Two of
the three model families on Track 1 fail it, and they appear in the table with
the verdict against them.

Usage:
    python -m src.models.report
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

from src.utils.config import Config, load_config
from src.utils.logging import get_logger

log = get_logger(__name__)

TRACK_LABEL = {
    "target_log_comp_t2": "Track 1 — compensation at T+2",
    "target_log_comp_t3": "Track 1 — compensation at T+3",
    "target_log_mv_t2": "Track 2 — market value at T+2",
    "target_log_mv_t3": "Track 2 — market value at T+3",
    "target_any_fee_transfer_t2": "Track 2 — any fee-bearing sale within 2 years",
}


def _fmt(value, digits: int = 4, dash: str = "—") -> str:
    if value is None:
        return dash
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render(results: dict, diagnostics: dict | None) -> str:
    L = [
        "# Phase 5 — Modelling and Temporal Validation",
        "",
        f"Generated: {results['generated_at']}",
        f"Random seed: {results['random_seed']}",
        "",
        "Every figure here is out-of-sample under expanding-window rolling-origin "
        "validation: train on seasons up to S, test on S+1. Hyperparameters are "
        "chosen inside each training fold on a held-out training season, never "
        "against the test fold.",
        "",
        "**Label coverage appears in the same row as every metric.** "
        "METHODOLOGY §15.2 requires that, because Track 2's label coverage "
        "changes across exactly the folds validation uses, and a performance "
        "trend read without a coverage trend beside it is not a performance "
        "trend.",
        "",
    ]

    for target, res in results["by_target"].items():
        if "summary" not in res:
            L += [f"## {TRACK_LABEL.get(target, target)}", "",
                  f"_{res.get('error', 'not evaluated')}_", ""]
            continue
        L += _target_section(target, res)

    if diagnostics:
        L += _diagnostics_section(diagnostics)

    L += [
        "---",
        "",
        "Reproduce with `python -m src.models.train`, "
        "`python -m src.models.diagnostics` and `python -m src.models.report`. "
        "Nothing in this document is transcribed by hand.",
        "",
    ]
    return "\n".join(L)


def _target_section(target: str, res: dict) -> list[str]:
    summary = res["summary"]
    key = summary["metric"]
    primary = res["primary_baseline"]
    design = res["design"]

    L = [
        f"## {TRACK_LABEL.get(target, target)}",
        "",
        f"`{target}` · {design['rows']:,} rows · {design['columns']} columns · "
        f"seasons {design['seasons'][0]}–{design['seasons'][-1]} · "
        f"{len(res['folds'])} folds"
        + (f" · positive rate {100 * design['positive_rate']:.1f}%"
           if design.get("positive_rate") is not None else ""),
        "",
        f"**The bar: `{primary}`.** METHODOLOGY §15.1 requires it be beaten, not "
        "reported alongside.",
        "",
        f"| Model | {key.upper()} mean | min | max | sd | vs bar | Beats bar |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    ordered = sorted(summary["by_model"].items(),
                     key=lambda kv: -kv[1][f"{key}_mean"])
    for name, row in ordered:
        verdict = summary["vs_primary_baseline"].get(name)
        delta = _fmt(verdict["mean_delta"], 4) if verdict else "—"
        beats = verdict["beats_baseline_in_folds"] if verdict else "— (is the bar)"
        mark = ""
        if verdict and verdict["beats_baseline_in_every_fold"]:
            mark = " ✅"
        elif verdict:
            mark = " ❌"
        L.append(f"| `{name}` | {_fmt(row[f'{key}_mean'])} | "
                 f"{_fmt(row[f'{key}_min'])} | {_fmt(row[f'{key}_max'])} | "
                 f"{_fmt(row[f'{key}_sd'])} | {delta} | {beats}{mark} |")

    best = summary["best_model"]
    L += ["", f"### Per fold — `{best}`", "",
          "Coverage is the share of the eligible population whose label exists "
          "in that test season.", ""]
    rows = res["by_model"].get(best, [])
    if key == "r2":
        L += ["| Test season | Train | **Label coverage** | n | R² | MAE | RMSE |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for r in rows:
            L.append(f"| {r['test_season']} | {r['train_seasons']} | "
                     f"**{100 * r['label_coverage']:.1f}%** | {r['n']} | "
                     f"{_fmt(r['r2'])} | {_fmt(r['mae'])} | {_fmt(r['rmse'])} |")
    else:
        L += ["| Test season | Train | **Label coverage** | n | Positives | AUC | AP | Brier |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in rows:
            L.append(f"| {r['test_season']} | {r['train_seasons']} | "
                     f"**{100 * r['label_coverage']:.1f}%** | {r['n']} | "
                     f"{r.get('positives', '—')} | {_fmt(r['auc'])} | "
                     f"{_fmt(r.get('average_precision'))} | {_fmt(r.get('brier'))} |")

    L += _confound_section(res, key)
    L += _uncertainty_section(res)
    return L + [""]


def _confound_section(res: dict, key: str) -> list[str]:
    cc = res.get("coverage_confound", {})
    L = ["", "### Does the fold trend survive holding coverage constant?", ""]
    if not cc.get("applicable"):
        return L + [f"_Not applicable: {cc.get('reason', 'unknown')}._", ""]

    L += [
        f"Panel coverage spans {100 * cc['panel_coverage_range'][0]:.1f}%–"
        f"{100 * cc['panel_coverage_range'][1]:.1f}%, but the **scored test folds** "
        f"span only {100 * cc['test_fold_coverage_range'][0]:.1f}%–"
        f"{100 * cc['test_fold_coverage_range'][1]:.1f}% — the thin early seasons "
        "are only ever training data. Quoting the panel range as the range "
        "validation is exposed to would overstate the confound.",
        "",
        "Each fold is thinned to the earliest fold's coverage by keeping its "
        "highest-minutes rows, because coverage is not missing at random "
        "(DISCOVERY §10.3). An approximation of the earlier era's selection, "
        "not a reconstruction of it.",
        "",
        f"| Test season | Coverage | Kept | n full → matched | {key.upper()} full | {key.upper()} coverage-matched |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for f in cc["by_fold"]:
        L.append(f"| {f['test_season']} | {100 * f['label_coverage']:.1f}% | "
                 f"{100 * f['kept_share']:.0f}% | {f['n_full']} → {f['n_matched']} | "
                 f"{_fmt(f['full'].get(key))} | {_fmt(f['coverage_matched'].get(key))} |")

    survives = cc["trend_survives"]
    material = cc.get("trend_is_material", True)
    implied = cc.get("implied_change_full")

    L += [
        "",
        f"Trend per season: **{_fmt(cc['trend_full'], 5)}** as measured, "
        f"**{_fmt(cc['trend_coverage_matched'], 5)}** coverage-matched. Implied "
        f"total movement across the {cc.get('trend_span_seasons', '?')} scored "
        f"intervals: **{_fmt(implied, 4)}**.",
        "",
    ]
    if not material:
        L += [
            "**There is no material trend to explain.** The implied movement "
            "across the whole panel is smaller than 0.05, which is the "
            "threshold below which a slope is not worth the word. So the "
            "coverage confound METHODOLOGY §15.2 blocked on does not arise "
            "here — not because it was ruled out, but because there is no "
            "trend claim for it to contaminate, and none is made.",
            "",
            ("The direction also fails to survive coverage matching "
             f"({_fmt(cc['trend_full'], 5)} → {_fmt(cc['trend_coverage_matched'], 5)}, "
             "sign reverses), which is a second reason not to read anything "
             "into it." if not survives else
             "The direction survives coverage matching, which says the small "
             "movement is at least not a coverage artefact — it remains too "
             "small to describe."),
            "",
        ]
    elif survives:
        L += ["**The trend is material and survives coverage matching.**", ""]
    else:
        L += [
            "**The trend is material and does NOT survive coverage matching.** "
            "Per METHODOLOGY §15.2 requirement 4, no fold trend is claimed for "
            "this target: the apparent movement is a coverage artefact, and the "
            "honest statement is that fold-to-fold variation here is not "
            "evidence of the model getting better or worse over time.",
            "",
        ]
    return L + _composition_section(res)


def _composition_section(res: dict) -> list[str]:
    comp = res.get("composition", {})
    drift = comp.get("drift", {})
    if not drift:
        return []
    L = [
        "### Is rising coverage adding more of the same players, or different ones?",
        "",
        "Thinning a fold fixes a size difference. It cannot fix a labelled set "
        "drawn from a systematically different part of the population, which is "
        "a different problem with a different remedy (METHODOLOGY §15.2, "
        "requirement 3). Standardised mean difference, labelled minus "
        "unlabelled, per season.",
        "",
        "| Covariate | SMD first season | SMD last season | Range | Same sign throughout |",
        "| --- | ---: | ---: | ---: | :---: |",
    ]
    for name, row in drift.items():
        L.append(f"| `{name}` | {_fmt(row['smd_first'], 3)} | "
                 f"{_fmt(row['smd_last'], 3)} | {_fmt(row['range'], 3)} | "
                 f"{'yes' if row['always_same_sign'] else '**no — sign flips**'} |")
    L.append("")
    return L


def _uncertainty_section(res: dict) -> list[str]:
    unc = res.get("uncertainty", {})
    if not unc.get("usable"):
        return ["", "### Uncertainty", "",
                f"_Not evaluated: {unc.get('reason', 'unknown')}._", ""]

    L = ["", "### Interval calibration", ""]
    if "summary" in unc:
        L += [
            "Split conformal, calibrated on a held-out training season per fold. "
            "The guarantee holds under exchangeability and a temporal panel is "
            "not exchangeable, so the empirical coverage below is the result and "
            "the nominal level is only the claim being tested.",
            "",
            "| Interval | Nominal | Empirical | Error | Folds on target | Median width | Verdict |",
            "| --- | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        for name, row in sorted(unc["summary"].items()):
            L.append(f"| `{name}` | {100 * row['nominal']:.0f}% | "
                     f"{100 * row['pooled_empirical_coverage']:.1f}% | "
                     f"{row['coverage_error']:+.3f} | {row['folds_on_target']} | "
                     f"×{row['median_width_as_multiple']:.2f} | "
                     f"{'**calibrated**' if row['calibrated'] else '**NOT calibrated**'} |")
        L += ["", "Width is shown as a multiplicative factor because the target "
              "is on a log scale: ×2.5 means the interval spans a factor of 2.5 "
              "in dollars or euros.", ""]

    cal = unc.get("calibration")
    if cal and cal.get("usable"):
        rec = unc.get("recalibrated")
        L += [
            "A ranking metric and a calibration metric answer different "
            "questions. AUC says the order is right; these say whether the "
            "numbers attached to the order mean anything.",
            "",
            "| | Brier | Skill vs base rate | Max calibration gap |",
            "| --- | ---: | ---: | ---: |",
            f"| Raw scores | {_fmt(cal['brier'])} | "
            f"{cal['brier_skill_vs_base_rate']:+.3f} | {_fmt(cal['max_absolute_gap'], 3)} |",
        ]
        if rec and rec.get("usable"):
            L.append(f"| After isotonic recalibration | {_fmt(rec['brier'])} | "
                     f"{rec['brier_skill_vs_base_rate']:+.3f} | "
                     f"{_fmt(rec['max_absolute_gap'], 3)} |")
        L += ["", "| Test season | Base rate | Raw skill | Raw gap | Recal skill | Recal gap |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
        raw_by = unc.get("calibration_by_fold", {})
        rec_by = unc.get("recalibrated_by_fold", {})
        for season in sorted(raw_by, key=int):
            r = raw_by[season]
            q = rec_by.get(season, {})
            if not r.get("usable"):
                continue
            L.append(f"| {season} | {_fmt(r['base_rate'], 3)} | "
                     f"{r['brier_skill_vs_base_rate']:+.3f} | "
                     f"{_fmt(r['max_absolute_gap'], 3)} | "
                     f"{q['brier_skill_vs_base_rate']:+.3f} | "
                     f"{_fmt(q['max_absolute_gap'], 3)} |"
                     if q.get("usable") else
                     f"| {season} | {_fmt(r['base_rate'], 3)} | "
                     f"{r['brier_skill_vs_base_rate']:+.3f} | "
                     f"{_fmt(r['max_absolute_gap'], 3)} | — | — |")
        if unc.get("recalibration"):
            L += ["", unc["recalibration"], ""]
    return L


def _diagnostics_section(diag: dict) -> list[str]:
    L = ["---", "", "# Diagnostics", ""]
    for target, res in diag["by_target"].items():
        L += [f"## {TRACK_LABEL.get(target, target)}", ""]

        mc = res["multicollinearity"]
        severe = [v for v in mc["variance_inflation"] if v["severity"] == "severe"]
        L += [
            "### Multicollinearity (brief §19)",
            "",
            f"{len(mc['pairs_above_threshold'])} feature pairs correlate at or "
            f"above {mc['threshold']:.2f}; {len(severe)} features carry a "
            f"variance inflation factor at or above 10.",
            "",
            "This does not bias predictions. It destroys the *interpretation* — "
            "which matters, because brief §28 asks for an explanation a sporting "
            "director can read, and a coefficient with a VIF of 40 is not one.",
            "",
            "| Feature | VIF | Severity |",
            "| --- | ---: | --- |",
        ]
        for v in mc["variance_inflation"][:10]:
            L.append(f"| `{v['feature']}` | {_fmt(v['vif'], 1)} | {v['severity']} |")

        stab = mc.get("coefficient_stability", {})
        if stab.get("applicable") and stab.get("pairs"):
            L += ["", "**What a coefficient does when its collinear partner is "
                  "dropped**, on the last fold. A large change means the "
                  "coefficient was never that feature's effect.", "",
                  "| Pair | r | Coefficient with partner | Without | Change | Sign flips |",
                  "| --- | ---: | ---: | ---: | ---: | :---: |"]
            for row in stab["pairs"]:
                L.append(f"| {row['pair']} | {row['pearson_r']} | "
                         f"{_fmt(row['coef_with_partner'])} | "
                         f"{_fmt(row['coef_without_partner'])} | "
                         f"{_fmt(row['absolute_change'])} | "
                         f"{'**yes**' if row['sign_flips'] else 'no'} |")

        ab = res["ablation"]
        key = ab["metric"]
        L += [
            "", "### Ablation (brief §33)", "",
            f"Full model: {key.upper()} {_fmt(ab.get(f'{key}_full_model'))}. "
            "*Loss* is what removing the group costs; *alone* is what the group "
            "achieves by itself. A group that costs nothing to remove is not "
            "necessarily useless — it may be duplicated by another group, which "
            "is what a high *alone* score beside a low *loss* means.",
            "",
            f"| Feature group | Columns | {key.upper()} without | Loss | {key.upper()} alone |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for row in ab["by_group"]:
            L.append(f"| `{row['group']}` | {row['columns_removed']} | "
                     f"{_fmt(row.get(f'{key}_without_group'))} | "
                     f"**{_fmt(row.get('loss'))}** | "
                     f"{_fmt(row.get(f'{key}_group_alone'))} |")

        pm = res.get("position_models", {})
        if pm.get("applicable"):
            L += [
                "", "### Position-specific models (brief §23, gate condition §15.3)", "",
                f"Pooled with position as a feature, against a separate model per "
                f"position. A separate model is fitted only where a position has "
                f"at least {pm['min_rows_threshold']} rows — a threshold "
                f"{pm['threshold_set']}.",
                "",
                "| Position | Rows | Separate tested | Pooled | Separate | Separate wins | Δ |",
                "| --- | ---: | :---: | ---: | ---: | ---: | ---: |",
            ]
            for row in pm["by_position"]:
                if row.get("separate_model_tested") and "mean_delta" in row:
                    L.append(f"| {row['position']} | {row['rows']} | yes | "
                             f"{_fmt(row[f'pooled_{key}'])} | "
                             f"{_fmt(row[f'separate_{key}'])} | "
                             f"{row['separate_wins']} | {row['mean_delta']:+.4f} |")
                else:
                    L.append(f"| {row['position']} | {row['rows']} | no | — | — | — | "
                             f"_{row.get('reason_not_tested', '')}_ |")
            L += ["", pm["goalkeepers"], ""]
    return L


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    reports = cfg.path("reports")

    results = json.loads((reports / "model_results.json").read_text(encoding="utf-8"))
    diag_path = reports / "model_diagnostics.json"
    diagnostics = (json.loads(diag_path.read_text(encoding="utf-8"))
                   if diag_path.exists() else None)
    if diagnostics is None:
        log.warning("no model_diagnostics.json -- run `python -m src.models.diagnostics`")

    out = reports / "model_performance.md"
    out.write_text(render(results, diagnostics), encoding="utf-8")
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
