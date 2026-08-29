"""Three diagnostics the brief asks for, and the gate made conditions.

**§19 — multicollinearity.** Phase 4 handed over a list of near-duplicate pairs
rather than a surprise. This runs the audit properly, against the assembled
matrix: variance inflation factors, the pairs above a correlation threshold, and
what happens to a linear model's coefficients when one member of a pair is
dropped. Multicollinearity is not leakage and does not bias predictions — it
destroys the *interpretation*, which matters because brief §28 asks for an
explanation a sporting director can read.

**§33 — ablation.** Feature groups are removed one at a time and the model is
re-scored, so "which features matter" is answered by measurement rather than by
an importance plot. Importances say what the model used; ablation says what it
would have lost. Those differ whenever features are correlated, which here they
demonstrably are.

**§15.3 — position models.** Brief §23 asks for the comparison to be made
empirically and warns against assuming position-specific models are better. So
the pooled model with position interactions is the default and separate models
are fitted only where n supports it — with the threshold fixed in advance, and
the comparison reported for positions that were tried and lost as well as won.
Goalkeepers are separate on the §13 rationale, not on sample size.

Usage:
    python -m src.models.diagnostics
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

from src.models import baselines, design, validation, zoo
from src.utils.config import Config, load_config
from src.utils import jsonio
from src.utils.logging import get_logger

log = get_logger(__name__)

# Correlation at or above which a pair is reported by the §19 audit.
COLLINEAR_THRESHOLD = 0.90

# Variance inflation above which a coefficient's sign and size should not be
# read. 10 is the conventional line; 5 is the cautious one, and both are
# reported because the convention is a convention.
VIF_WARN = 5.0
VIF_SEVERE = 10.0

# Minimum rows in a position before a separate model is fitted. Fixed HERE,
# before any result is seen, so the threshold cannot be chosen to make a
# particular position qualify.
MIN_ROWS_FOR_POSITION_MODEL = 400

# Feature groups for the ablation. Each is a family with a shared derivation,
# so removing one answers a question a person would actually ask.
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "monetary": ("guaranteed_compensation", "base_salary", "market_value_eur",
                 "guaranteed_compensation_prev", "market_value_eur_prev",
                 "log_guaranteed_compensation_growth_1y",
                 "log_market_value_eur_growth_1y",
                 "comp_above_max_budget_charge_estimated",
                 "salary_staleness_days", "mv_staleness_days",
                 "salary_season", "salary_is_for_feature_season"),
    "age": ("age_at_prediction_date", "age_at_league_year_end", "age_squared",
            "position_peak_age_estimated", "years_from_position_peak_estimated"),
    "playing_time": ("minutes_played", "count_games", "team_games_scheduled",
                     "minutes_share_of_available", "career_minutes_to_date"),
    "attacking": ("shots_p90", "shots_on_target_p90", "goals_p90", "xgoals_p90",
                  "key_passes_p90", "primary_assists_p90", "xassists_p90",
                  "goals_plus_primary_assists_p90", "xgoals_plus_xassists_p90",
                  "goals_minus_xgoals_p90", "primary_assists_minus_xassists_p90",
                  "shot_accuracy", "xgoals_per_shot", "points_added_p90",
                  "xpoints_added_p90", "ga_shooting_p90", "ga_receiving_p90"),
    "passing": ("attempted_passes_p90", "pass_completion_percentage",
                "xpass_completion_percentage",
                "passes_completed_over_expected_p100", "avg_pass_distance_yds",
                "avg_vertical_pass_distance_yds", "share_team_touches",
                "ga_passing_p90"),
    "defending_and_duels": ("ga_interrupting_p90", "ga_interrupting_p90_padj",
                            "ga_fouling_p90", "ga_dribbling_p90"),
    "team_context": ("team_xgoals_for_p_game", "team_xgoals_against_p_game",
                     "team_points_per_game", "team_possession_proxy",
                     "xg_plus_xa_share_of_team", "multi_club_season",
                     "exclude_from_team_adjusted", "n_teams"),
    "trajectory": ("minutes_played_prev", "minutes_played_delta_1y",
                   "minutes_played_trailing_3y_mean",
                   "minutes_share_of_available_prev",
                   "minutes_share_of_available_delta_1y",
                   "minutes_share_of_available_trailing_3y_mean",
                   "xgoals_plus_xassists_p90_prev",
                   "xgoals_plus_xassists_p90_delta_1y",
                   "xgoals_plus_xassists_p90_trailing_3y_mean",
                   "ga_total_p90_prev", "ga_total_p90_delta_1y",
                   "ga_total_p90_trailing_3y_mean",
                   "passes_completed_over_expected_p100_prev",
                   "passes_completed_over_expected_p100_delta_1y",
                   "passes_completed_over_expected_p100_trailing_3y_mean",
                   "seasons_observed_to_date", "is_first_observed_season",
                   "seasons_since_previous_observation"),
    "transfermarkt_presence": ("tm_matched", "prior_transfers_known",
                               "prior_transfers_with_fee_known",
                               "prior_transfers_ambiguous",
                               "days_since_last_known_transfer"),
    "roster_rules": ("u22_slot_eligible_estimated", "height_cm"),
}


# --------------------------------------------------------------------------
# §19 -- multicollinearity
# --------------------------------------------------------------------------

def variance_inflation(X: pd.DataFrame, columns: list[str],
                       max_columns: int = 60) -> list[dict]:
    """VIF per column, computed by regressing each on the rest.

    Uses the correlation matrix inverse rather than fitting n regressions: the
    diagonal of the inverse correlation matrix IS the VIF vector, and it is one
    decomposition instead of sixty fits. Where the matrix is singular — which
    perfect collinearity produces — the pseudo-inverse is used and the affected
    columns are reported as infinite rather than crashing.
    """
    cols = [c for c in columns if c in X.columns][:max_columns]
    M = X[cols].astype(float)
    M = M.loc[:, M.std() > 0]
    if M.shape[1] < 2:
        return []
    corr = M.corr().to_numpy()
    corr = np.nan_to_num(corr, nan=0.0)
    try:
        inv = np.linalg.inv(corr)
        singular = False
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(corr)
        singular = True
    vifs = np.diag(inv)
    out = []
    for name, v in zip(M.columns, vifs):
        value = float(v)
        out.append({
            "feature": name,
            "vif": round(value, 2) if np.isfinite(value) else None,
            "severity": ("severe" if value >= VIF_SEVERE else
                         "elevated" if value >= VIF_WARN else "ok"),
            "matrix_singular": singular,
        })
    return sorted(out, key=lambda d: -(d["vif"] or 0))


def collinear_pairs(X: pd.DataFrame, columns: list[str],
                    threshold: float = COLLINEAR_THRESHOLD) -> list[dict]:
    cols = [c for c in columns if c in X.columns]
    corr = X[cols].astype(float).corr()
    out = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) >= threshold:
                out.append({"a": a, "b": b, "pearson_r": round(float(r), 4)})
    return sorted(out, key=lambda d: -abs(d["pearson_r"]))


def coefficient_stability(d: design.Design, folds: list[validation.Fold],
                          seed: int, pairs: list[dict]) -> dict:
    """What a linear model's coefficients do when a collinear partner is dropped.

    The practical consequence of §19: with two nearly identical columns, the fit
    can put a large positive weight on one and a large negative weight on the
    other, and the pair's *sum* is stable while each coefficient is noise. A
    reader shown one of those coefficients would draw a conclusion the data does
    not support, which is why brief §28's explanation section depends on this.
    """
    if not pairs or d.task != "regression":
        return {"applicable": False}
    fold = folds[-1]
    seasons = d.seasons.to_numpy()
    tr_idx = np.flatnonzero(np.isin(seasons, fold.train_seasons))
    te_idx = np.flatnonzero(seasons == fold.test_season)

    tr, te = design.prepare_linear(d.X.iloc[tr_idx], d.X.iloc[te_idx],
                                   d.numeric, d.categorical)
    full = zoo.fit_linear("ridge", tr, d.y.iloc[tr_idx], te,
                          seasons[tr_idx], d.task, seed)
    base = dict(zip(full.feature_names, full.coefficients))

    rows = []
    for pair in pairs[:5]:
        drop = pair["b"]
        if drop not in tr.columns:
            continue
        reduced = zoo.fit_linear("ridge", tr.drop(columns=[drop]),
                                 d.y.iloc[tr_idx], te.drop(columns=[drop]),
                                 seasons[tr_idx], d.task, seed)
        after = dict(zip(reduced.feature_names, reduced.coefficients))
        kept = pair["a"]
        if kept not in base or kept not in after:
            continue
        rows.append({
            "pair": f"{pair['a']} ~ {pair['b']}",
            "pearson_r": pair["pearson_r"],
            "coef_with_partner": round(float(base[kept]), 4),
            "coef_without_partner": round(float(after[kept]), 4),
            "absolute_change": round(abs(float(after[kept]) - float(base[kept])), 4),
            "sign_flips": bool(np.sign(base[kept]) != np.sign(after[kept])
                               and base[kept] != 0 and after[kept] != 0),
        })
    return {"applicable": True, "fold": fold.name, "pairs": rows}


# --------------------------------------------------------------------------
# §33 -- ablation
# --------------------------------------------------------------------------

def ablation(d: design.Design, folds: list[validation.Fold], seed: int) -> dict:
    """Re-score with each feature group removed, one at a time.

    Reported as the LOSS from removing a group, so a large number means the group
    was carrying something. A group whose removal costs nothing is not
    necessarily useless — it may be duplicated by another group — and the table
    says so rather than inviting the deletion.
    """
    key = "r2" if d.task == "regression" else "auc"
    seasons = d.seasons.to_numpy()

    def score_with(columns: list[str]) -> float | None:
        scores = []
        for fold in folds:
            tr_idx = np.flatnonzero(np.isin(seasons, fold.train_seasons))
            te_idx = np.flatnonzero(seasons == fold.test_season)
            if len(te_idx) < validation.MIN_TEST_ROWS:
                continue
            cats = [c for c in d.categorical if c in columns]
            tr, te = design.prepare_tree(
                d.X.iloc[tr_idx][columns], d.X.iloc[te_idx][columns], cats)
            fitted = zoo.fit_tree(tr, d.y.iloc[tr_idx], te,
                                  seasons[tr_idx], d.task, seed)
            if fitted is None:
                continue
            m = validation.score(d.task, d.y.iloc[te_idx].to_numpy(),
                                 fitted.predictions)
            if m.get(key) is not None:
                scores.append(m[key])
        return float(np.mean(scores)) if scores else None

    all_columns = list(d.X.columns)
    full = score_with(all_columns)
    rows = []
    for group, members in FEATURE_GROUPS.items():
        present = [c for c in members if c in all_columns]
        if not present:
            continue
        remaining = [c for c in all_columns if c not in present]
        if len(remaining) < 5:
            continue
        without = score_with(remaining)
        rows.append({
            "group": group,
            "columns_removed": len(present),
            f"{key}_without_group": round(without, 4) if without is not None else None,
            "loss": round(full - without, 4) if (full is not None and without is not None) else None,
        })
    # Also: the group ALONE, which separates "carries information" from
    # "carries information nothing else has".
    for row in rows:
        members = [c for c in FEATURE_GROUPS[row["group"]] if c in all_columns]
        cats = [c for c in d.categorical if c in members]
        alone = score_with(members + [c for c in d.categorical if c not in cats][:0])
        row[f"{key}_group_alone"] = round(alone, 4) if alone is not None else None

    return {"metric": key, f"{key}_full_model": round(full, 4) if full else None,
            "by_group": sorted(rows, key=lambda r: -(r["loss"] or -9))}


# --------------------------------------------------------------------------
# §15.3 / §23 -- position models
# --------------------------------------------------------------------------

def position_models(cfg: Config, frame: pd.DataFrame, target: str,
                    seed: int) -> dict:
    """Pooled versus per-position, decided empirically and reported either way.

    The pooled model already carries position as a one-hot feature, so the
    comparison is not "with position information" against "without" — it is
    "one model that shares strength across positions" against "several that do
    not". With 256 rows at attacking midfield, sharing strength is likely to
    win, and the point is to show that rather than assume it.
    """
    d = design.build(frame, target, goalkeepers="exclude")
    d.frame_view = _view(frame, d, target)
    folds = validation.rolling_origin(d.seasons.tolist())
    key = "r2" if d.task == "regression" else "auc"
    seasons = d.seasons.to_numpy()
    pos = d.frame_view["general_position"].astype(str).to_numpy()

    counts = pd.Series(pos).value_counts().to_dict()

    # Pooled predictions, per fold, kept so the per-position slice of the POOLED
    # model can be compared against a model fitted only on that position.
    pooled_pred: dict[int, np.ndarray] = {}
    for fold in folds:
        tr_idx = np.flatnonzero(np.isin(seasons, fold.train_seasons))
        te_idx = np.flatnonzero(seasons == fold.test_season)
        tr, te = design.prepare_tree(d.X.iloc[tr_idx], d.X.iloc[te_idx], d.categorical)
        fitted = zoo.fit_tree(tr, d.y.iloc[tr_idx], te, seasons[tr_idx], d.task, seed)
        if fitted is not None:
            pooled_pred[fold.test_season] = fitted.predictions

    rows = []
    for position, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        tested = n >= MIN_ROWS_FOR_POSITION_MODEL
        entry = {"position": position, "rows": int(n),
                 "separate_model_tested": tested,
                 "reason_not_tested": (None if tested else
                                       f"{n} rows is below the pre-set "
                                       f"{MIN_ROWS_FOR_POSITION_MODEL}-row threshold")}
        if tested:
            pooled_scores, separate_scores = [], []
            for fold in folds:
                te_idx = np.flatnonzero((seasons == fold.test_season) & (pos == position))
                tr_idx = np.flatnonzero(np.isin(seasons, fold.train_seasons)
                                        & (pos == position))
                if len(te_idx) < 30 or len(tr_idx) < 100:
                    continue
                truth = d.y.iloc[te_idx].to_numpy()
                # Pooled model, sliced to this position's rows.
                all_te = np.flatnonzero(seasons == fold.test_season)
                if fold.test_season not in pooled_pred:
                    continue
                slice_map = {ix: j for j, ix in enumerate(all_te)}
                sel = [slice_map[i] for i in te_idx if i in slice_map]
                pm = validation.score(d.task, truth,
                                      pooled_pred[fold.test_season][sel])
                # Separate model, this position only.
                tr, te = design.prepare_tree(d.X.iloc[tr_idx], d.X.iloc[te_idx],
                                             d.categorical)
                fitted = zoo.fit_tree(tr, d.y.iloc[tr_idx], te,
                                      seasons[tr_idx], d.task, seed)
                if fitted is None:
                    continue
                sm = validation.score(d.task, truth, fitted.predictions)
                if pm.get(key) is not None and sm.get(key) is not None:
                    pooled_scores.append(pm[key])
                    separate_scores.append(sm[key])
            if pooled_scores:
                entry[f"pooled_{key}"] = round(float(np.mean(pooled_scores)), 4)
                entry[f"separate_{key}"] = round(float(np.mean(separate_scores)), 4)
                entry["separate_wins"] = (
                    f"{sum(s > p for s, p in zip(separate_scores, pooled_scores))}"
                    f"/{len(pooled_scores)}")
                entry["mean_delta"] = round(
                    float(np.mean(np.array(separate_scores) - np.array(pooled_scores))), 4)
        rows.append(entry)

    return {
        "applicable": True,
        "metric": key,
        "min_rows_threshold": MIN_ROWS_FOR_POSITION_MODEL,
        "threshold_set": "in advance, in diagnostics.py, before any result",
        "goalkeepers": ("Excluded from this comparison and modelled separately "
                        "on the brief §13 rationale -- ASA publishes distinct "
                        "goalkeeper endpoints and the two feature sets are "
                        "disjoint, so a keeper would be pooled on a scale he "
                        "does not share. That holds at any n."),
        "by_position": rows,
    }


# --------------------------------------------------------------------------

def run(cfg: Config, frame: pd.DataFrame, target: str) -> dict:
    seed = int(cfg.require("project", "random_seed"))
    d = design.build(frame, target, goalkeepers="exclude")
    d.frame_view = _view(frame, d, target)
    folds = validation.rolling_origin(d.seasons.tolist())

    numeric = [c for c in d.numeric if c in d.X.columns]
    pairs = collinear_pairs(d.X, numeric)
    return {
        "target": target,
        "multicollinearity": {
            "threshold": COLLINEAR_THRESHOLD,
            "pairs_above_threshold": pairs,
            "variance_inflation": variance_inflation(d.X, numeric),
            "coefficient_stability": coefficient_stability(d, folds, seed, pairs),
        },
        "ablation": ablation(d, folds, seed),
        "position_models": position_models(cfg, frame, target, seed),
    }


def _view(frame: pd.DataFrame, d: design.Design, target: str) -> pd.DataFrame:
    rows = frame[frame["in_population"]
                 & frame[f"horizon_reached_t{d.horizon}"].astype(bool)
                 & frame[target].notna()]
    return rows[~rows["is_goalkeeper"].astype(bool)].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--target", action="append", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    frame = pd.read_parquet(cfg.path("processed") / "model_frame.parquet")
    targets = a.target or ["target_log_comp_t2", "target_log_mv_t2",
                           "target_any_fee_transfer_t2"]

    out = {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "by_target": {}}
    for target in targets:
        log.info("=== diagnostics: %s ===", target)
        out["by_target"][target] = run(cfg, frame, target)

    path = cfg.path("reports") / "model_diagnostics.json"
    path.write_text(jsonio.dumps(out), encoding="utf-8")
    log.info("wrote %s", path)

    for target, res in out["by_target"].items():
        mc = res["multicollinearity"]
        severe = [v for v in mc["variance_inflation"] if v["severity"] == "severe"]
        log.info("%s: %d collinear pairs >= %.2f, %d features with VIF >= %.0f",
                 target, len(mc["pairs_above_threshold"]), COLLINEAR_THRESHOLD,
                 len(severe), VIF_SEVERE)
        ab = res["ablation"]
        key = ab["metric"]
        for row in ab["by_group"][:5]:
            log.info("    ablate %-22s loss %s", row["group"], row["loss"])
        for row in res["position_models"].get("by_position", []):
            if row.get("separate_model_tested") and "mean_delta" in row:
                log.info("    position %-4s n=%4d  pooled %.4f vs separate %.4f "
                         "(separate wins %s)", row["position"], row["rows"],
                         row[f"pooled_{key}"], row[f"separate_{key}"],
                         row["separate_wins"])


if __name__ == "__main__":
    main()
