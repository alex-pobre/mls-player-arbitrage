# LEAKAGE_AUDIT.md

**Generated** by `python -m src.features.registry`. The declarations live in `src/features/registry.py` beside the code, and a panel column with no declaration fails the build. A leakage audit maintained separately from the panel drifts the moment a column is added, and a drifted audit is worse than none: it reassures a reader about a table that no longer exists.

Generated: 2026-08-29T19:48:40+00:00
Snapshot (`as_of_date`): 2026-08-26

## The question this answers

Brief section 25: *"What exactly did the model know when making each historical prediction?"*

**Answer: everything dated at or before 1 February of the year following the feature season, and nothing else.** Every monetary value is joined as-of that timestamp and arrives with its own observation date and a staleness in days. Every transfer is expanded into a plausible event interval and classified against that timestamp before it can contribute to a count.

## Structural defences

Leakage here is prevented by table design rather than by review discipline, because review discipline does not survive a phase change.

| Defence | What it prevents | Where |
| --- | --- | --- |
| Salary is stored at `player × season × mlspa_release` grain | Collapsing compensation to an undated annual attribute, after which a T+1 release can reach a season-T row | `build_interim.build_asa` |
| Valuations are stored at `player × valuation_date` grain | "The 2023 value", which silently mixes an August and a December batch | `build_interim.build_transfermarkt` |
| `players.csv` passes a column whitelist | Six snapshot fields, one of which is close to a labelled answer | `TM_PLAYER_SAFE_COLUMNS` |
| `season_name` is dropped at the interim boundary | A career season list that leaks survival | `build_interim.build_asa` |
| Future-dated transfers are quarantined with a named reason | 492 contract-end placeholders becoming phantom transfer events | `build_interim.build_transfermarkt` |
| Window-boundary dates become intervals, not points | Treating a `01-01` stamp as a known event when its window ran to late April | `pit.resolve_event_interval` |
| Population frame comes from ASA at time T | Conditioning the population on being retained in a 2026 Transfermarkt snapshot | `panel.build_spine` |
| `DQ-020` sweeps every date column in every interim table | A new table or column carrying future dates that nobody remembered to check | `quality.check_no_future_dates_anywhere` |
| Every lag goes through one function that asserts its row ordering | A `shift(-1)`, which produces a feature built from season T+1 and looks like a column of plausible numbers | `trajectory.lag_within_player` |
| Targets are built in a separate module, from the panel, after every feature | A target reaching a feature through a shared intermediate frame | `build_model_frame.build` step 3 |
| The age peak is an expanding-window estimate | A curve fitted on the finished panel handing a 2016 row a summary of its own future | `trajectory.expanding_peak_age` |
| Both tables are coverage-guarded, not just the panel | A Phase 4 feature entering the model frame with no declared leakage status | `registry.audit_coverage` |

## Column-level audit

142 declarations covering 47 panel columns and 137 model-frame columns; 0 undeclared.

| Column | Table | Available at prediction date | Future information possible | Safe for model | Reason |
| --- | --- | :---: | :---: | :---: | --- |
| `player_id` | `prediction_points` | yes | no | no | Identifier, not a feature. Encoding it would fit player identity rather than player characteristics. |
| `season` | `prediction_points` | yes | no | no | Fold key for temporal validation. Not a feature: including it invites the model to extrapolate a time trend it cannot validate. |
| `prediction_date` | `prediction_points` | yes | no | no | Metadata. Defines what the row knows. |
| `player_name` | `prediction_points` | yes | no | no | Presentation and manual review only. |
| `in_population` | `prediction_points` | yes | no | no | Population filter, set from ASA and never from Transfermarkt match success. |
| `birth_date` | `prediction_points` | yes | no | no | Player attribute, stable and knowable well before the prediction date. Used to derive age, not used directly. |
| `age_at_prediction_date` | `prediction_points` | yes | no | **yes** | Player attribute, stable and knowable well before the prediction date. |
| `age_at_league_year_end` | `prediction_points` | yes | no | **yes** | Player attribute, stable and knowable well before the prediction date. |
| `nationality` | `prediction_points` | yes | no | **yes** | Player attribute, stable and knowable well before the prediction date. |
| `height_cm` | `prediction_points` | yes | no | **yes** | Player attribute, stable and knowable well before the prediction date. Missing for 4.9% of the population. |
| `primary_broad_position` | `prediction_points` | yes | no | **yes** | Player attribute, stable and knowable well before the prediction date. |
| `primary_general_position` | `prediction_points` | yes | no | **yes** | Player attribute, stable and knowable well before the prediction date. |
| `general_position` | `prediction_points` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. Preferred over the career-level field, which is a present-day summary. |
| `first_observed_mls_season` | `prediction_points` | yes | no | **yes** | Backward-looking. Distinct from ASA's season_name career list, which is forward-looking and is dropped at the interim boundary. |
| `minutes_played` | `prediction_points` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. |
| `team_id` | `prediction_points` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. NULL rather than a guessed first element. |
| `team_ids` | `prediction_points` | yes | no | no | Reference only; the multi-club decision is carried by the flags below. |
| `n_teams` | `prediction_points` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. |
| `multi_club_season` | `prediction_points` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. Carried as a feature per the Phase 3 decision. |
| `exclude_from_team_adjusted` | `prediction_points` | yes | no | no | Contract with Phase 4: pooled multi-club totals cannot be attributed to one team environment, and ASA publishes no per-club minutes split, so minutes-weighting would invent an attribution. |
| `base_salary` | `prediction_points` | yes | no | **yes** | Joined as-of against the prediction date; the observation's own date and staleness travel with it and are asserted non-negative in tests. |
| `guaranteed_compensation` | `prediction_points` | yes | no | **yes** | Joined as-of against the prediction date; the observation's own date and staleness travel with it and are asserted non-negative in tests. |
| `salary_observed_at` | `prediction_points` | yes | no | no | Provenance. Asserted <= prediction_date in tests. |
| `salary_staleness_days` | `prediction_points` | yes | no | **yes** | A stale figure is a materially different feature from a fresh one, so the difference is exposed rather than hidden. |
| `salary_season` | `prediction_points` | yes | no | **yes** | Asserted never greater than `season`: a T+1 salary reaching a season-T row is the exact failure the event-grained salary table prevents. |
| `salary_is_for_feature_season` | `prediction_points` | yes | no | **yes** | Informative: a player absent from the final season-T release carries an older figure, which is genuinely what a club knew. |
| `salary_season_lag` | `prediction_points` | yes | no | **yes** | As above. |
| `salary_team_id` | `prediction_points` | yes | no | no | Reference; team context comes from the performance side. |
| `comp_above_max_budget_charge_estimated` | `prediction_points` | yes | no | **yes** | Threshold is a published league figure with a named source per season, not a quantile of our own salary distribution. |
| `u22_slot_eligible_estimated` | `prediction_points` | yes | no | **yes** | Uses only age and first observed MLS season. The Phase 1 proposal to use contract timing was unusable: contract history does not exist and contract_expiration_date is banned. |
| `tm_player_id` | `prediction_points` | yes | no | no | Identifier. |
| `tm_matched` | `prediction_points` | yes | no | **yes** | Carried as an OBSERVED COVARIATE, never as a population filter. Phase 2 showed match status is informative: players who leave MLS are 14.6pp less likely to be matched. |
| `market_value_eur` | `prediction_points` | yes | no | **yes** | Joined as-of against the prediction date; the observation's own date and staleness travel with it and are asserted non-negative in tests. Sourced exclusively from the dated valuations table, never from players.csv's undated market_value_in_eur. |
| `mv_observed_at` | `prediction_points` | yes | no | no | Provenance. Asserted <= prediction_date in tests. |
| `mv_staleness_days` | `prediction_points` | yes | no | **yes** | Point-in-time carry-forward raises coverage above the naive 'valued in year T' measure; this column is what stops that being mistaken for extra information. |
| `prior_transfers_known` | `prediction_points` | yes | no | **yes** | Window-boundary dates are expanded into intervals first; only events whose whole interval precedes P are counted. |
| `prior_transfers_with_fee_known` | `prediction_points` | yes | no | **yes** | As above. Fee = 0 conflates free, loan and undisclosed; no transfer_type column exists to separate them. |
| `prior_transfers_ambiguous` | `prediction_points` | yes | no | **yes** | Counted, excluded from the known totals, and exposed so the exclusion is visible rather than implicit. |
| `days_since_last_known_transfer` | `prediction_points` | yes | no | **yes** | Joined as-of against the prediction date; the observation's own date and staleness travel with it and are asserted non-negative in tests. |
| `comp_target_observable_t2` | `prediction_points` | no | yes | no | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `comp_target_observable_t3` | `prediction_points` | no | yes | no | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `mv_target_observable_t2` | `prediction_points` | no | yes | no | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `mv_target_observable_t3` | `prediction_points` | no | yes | no | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `mv_target_lag_days_t2` | `prediction_points` | no | yes | no | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `mv_target_lag_days_t3` | `prediction_points` | no | yes | no | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `horizon_reached_t2` | `prediction_points` | yes | no | no | Structural: distinguishes 'no outcome' from 'outcome not yet due'. |
| `horizon_reached_t3` | `prediction_points` | yes | no | no | Structural. |
| `is_goalkeeper` | `model_frame` | yes | no | **yes** | Structural. Outfield columns are null for these rows and goalkeeper columns null for the rest, so the two scales cannot be compared by accident. |
| `shots_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `shots_on_target_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `goals_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `xgoals_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `key_passes_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `primary_assists_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `xassists_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `goals_plus_primary_assists_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `xgoals_plus_xassists_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `points_added_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `xpoints_added_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `goals_minus_xgoals_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `primary_assists_minus_xassists_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `shot_accuracy` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. A ratio already, so it is not divided by minutes a second time. |
| `xgoals_per_shot` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. Separates chance quality from chance volume, which xgoals_p90 confounds. |
| `attempted_passes_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `pass_completion_percentage` | `model_frame` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. |
| `xpass_completion_percentage` | `model_frame` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. |
| `passes_completed_over_expected_p100` | `model_frame` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. Kept as published: re-deriving it per 90 would measure passing volume a second time rather than passing quality. |
| `avg_pass_distance_yds` | `model_frame` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. |
| `avg_vertical_pass_distance_yds` | `model_frame` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. |
| `share_team_touches` | `model_frame` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. An involvement measure, and the closest thing ASA publishes to a usage rate. |
| `count_games` | `model_frame` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. |
| `ga_dribbling_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. Taken ABOVE AVERAGE, not raw: the benchmark is what makes a centre-back's passing comparable to a winger's on the same axis. |
| `ga_fouling_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. Taken ABOVE AVERAGE, not raw: the benchmark is what makes a centre-back's passing comparable to a winger's on the same axis. |
| `ga_interrupting_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. Taken ABOVE AVERAGE, not raw: the benchmark is what makes a centre-back's passing comparable to a winger's on the same axis. |
| `ga_passing_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. Taken ABOVE AVERAGE, not raw: the benchmark is what makes a centre-back's passing comparable to a winger's on the same axis. |
| `ga_receiving_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. Taken ABOVE AVERAGE, not raw: the benchmark is what makes a centre-back's passing comparable to a winger's on the same axis. |
| `ga_shooting_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. Taken ABOVE AVERAGE, not raw: the benchmark is what makes a centre-back's passing comparable to a winger's on the same axis. |
| `ga_total_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. The single best available summary of outfield on-ball contribution, and the metric the age-peak search uses. |
| `team_games_scheduled` | `model_frame` | yes | no | **yes** | Season T team aggregate. The denominator for availability, taken from the club's own schedule rather than a nominal 34: 2020 ran 23 games and expansion clubs do not always play a full season. |
| `minutes_share_of_available` | `model_frame` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. Brief section 13's availability feature. **Exceeds 1.0 on 365 of 5,515 population rows (6.6%), to a maximum of 1.14.** The cause is measured, not assumed: those players made no more appearances than their club played fixtures, so it is not extra competitions — ASA counts elapsed minutes including stoppage time, and an ever-present player therefore accumulates slightly more than 90 per match. The values are NOT clipped. A clip would turn 'played every minute of a long season' into 'played every minute', which is the distinction the feature exists to make. |
| `team_xgoals_for_p_game` | `model_frame` | yes | no | **yes** | Season T team aggregate, complete before the prediction date. NULL for a pooled multi-club season, where the totals belong to no single club and ASA publishes no per-club minutes split. |
| `team_xgoals_against_p_game` | `model_frame` | yes | no | **yes** | Season T team aggregate, complete before the prediction date. NULL for a pooled multi-club season, where the totals belong to no single club and ASA publishes no per-club minutes split. |
| `team_points_per_game` | `model_frame` | yes | no | **yes** | Season T team aggregate, complete before the prediction date. NULL for a pooled multi-club season, where the totals belong to no single club and ASA publishes no per-club minutes split. |
| `team_possession_proxy` | `model_frame` | yes | no | **yes** | Season T team aggregate, complete before the prediction date. NULL for a pooled multi-club season, where the totals belong to no single club and ASA publishes no per-club minutes split. A PROXY, and named one: passes attempted is a standard stand-in for possession but is not possession. |
| `xg_plus_xa_share_of_team` | `model_frame` | yes | no | **yes** | Season T team aggregate, complete before the prediction date. NULL for a pooled multi-club season, where the totals belong to no single club and ASA publishes no per-club minutes split. Brief section 14's team-relative measure: the same six expected goals mean different things in a side that created sixty and one that created thirty. |
| `ga_interrupting_p90_padj` | `model_frame` | yes | no | **yes** | Season T team aggregate, complete before the prediction date. NULL for a pooled multi-club season, where the totals belong to no single club and ASA publishes no per-club minutes split. A defender in a side holding 60% of the ball has 40% of the match to intercept in. Applied only to interrupting, the one component that is a defensive-opportunity count. |
| `gk_shots_faced_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `gk_goals_conceded_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `gk_saves_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `gk_xgoals_faced_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `gk_goals_minus_xgoals_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. The sign follows the source rather than being quietly flipped; a flipped sign that nobody documented is how a keeper ranking ends up upside down. |
| `gk_save_percentage` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. Uncorrected for shot quality; gk_goals_minus_xgoals_p90 is the corrected version. |
| `gk_share_headed_shots` | `model_frame` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. |
| `gk_ga_claiming_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `gk_ga_fielding_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `gk_ga_handling_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `gk_ga_passing_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `gk_ga_shotstopping_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `gk_ga_sweeping_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `gk_ga_total_p90` | `model_frame` | yes | no | **yes** | Season T rate, computed from a season that had finished before the prediction date. Per 90 minutes rather than as a total, so it measures output and not playing time; minutes travel separately. |
| `seasons_observed_to_date` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. |
| `is_first_observed_season` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. Also the flag that explains every null trajectory column on the row, so a model is told why they are missing. |
| `seasons_since_previous_observation` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. A player seen in 2017 and again in 2021 has no 'previous season' worth the name; the gap is carried so the staleness is a feature rather than a silent misdescription. |
| `career_minutes_to_date` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. Excludes season T, which is already a feature. |
| `minutes_played_prev` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. |
| `minutes_played_delta_1y` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. |
| `minutes_played_trailing_3y_mean` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. Excludes season T, so the trend is not partly a copy of the current value. |
| `minutes_share_of_available_prev` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. |
| `minutes_share_of_available_delta_1y` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. |
| `minutes_share_of_available_trailing_3y_mean` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. Excludes season T, so the trend is not partly a copy of the current value. |
| `xgoals_plus_xassists_p90_prev` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. |
| `xgoals_plus_xassists_p90_delta_1y` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. |
| `xgoals_plus_xassists_p90_trailing_3y_mean` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. Excludes season T, so the trend is not partly a copy of the current value. |
| `ga_total_p90_prev` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. |
| `ga_total_p90_delta_1y` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. |
| `ga_total_p90_trailing_3y_mean` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. Excludes season T, so the trend is not partly a copy of the current value. |
| `passes_completed_over_expected_p100_prev` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. |
| `passes_completed_over_expected_p100_delta_1y` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. |
| `passes_completed_over_expected_p100_trailing_3y_mean` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. Excludes season T, so the trend is not partly a copy of the current value. |
| `guaranteed_compensation_prev` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. Taken from the panel's own as-of join one row back, so it was knowable a full year before this row's prediction date. |
| `log_guaranteed_compensation_growth_1y` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. Log growth rather than a difference: both ends span orders of magnitude and a $2m rise means different things at each. |
| `market_value_eur_prev` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. Null for an unmatched player, and never imputed — the missingness is the survivorship signal the analysis measures. |
| `log_market_value_eur_growth_1y` | `model_frame` | yes | no | **yes** | Built only from seasons at or before T, by a shift that asserts its own row ordering (`trajectory.lag_within_player`). Null in a player's first observed season, which is information rather than a defect. CIRCULARITY WARNING: Transfermarkt anchors each valuation on the previous one, so this is partly a description of the valuer's updating rule. DISCOVERY 8.2 requires the Model A / Model B split precisely here. |
| `age_squared` | `model_frame` | yes | no | **yes** | Player attribute, stable and knowable well before the prediction date. Carried explicitly so a linear baseline can express a curve; a tree model ignores it harmlessly. |
| `position_peak_age_estimated` | `model_frame` | yes | no | **yes** | Expanding-window estimate. Fitting a peak on the finished panel and using it at 2016 would hand that row a summary of its own future, so the estimate at T sees only seasons < T and is null until three have accumulated. The 2018 estimate is therefore worse than the 2024 one, which is the honest state of the world rather than a defect. |
| `years_from_position_peak_estimated` | `model_frame` | yes | no | **yes** | Same expanding-window construction as the peak it is measured from. |
| `target_log_comp_t2` | `model_frame` | no | yes | no | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_comp_doubled_t2` | `model_frame` | no | yes | no | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_log_comp_t3` | `model_frame` | no | yes | no | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_comp_doubled_t3` | `model_frame` | no | yes | no | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_log_mv_t2` | `model_frame` | no | yes | no | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_mv_doubled_t2` | `model_frame` | no | yes | no | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_log_mv_t3` | `model_frame` | no | yes | no | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_mv_doubled_t3` | `model_frame` | no | yes | no | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_any_fee_transfer_t2` | `model_frame` | no | yes | no | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_significant_transfer_t2` | `model_frame` | no | yes | no | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_max_transfer_fee_eur_t2` | `model_frame` | no | yes | no | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_any_fee_transfer_t3` | `model_frame` | no | yes | no | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_significant_transfer_t3` | `model_frame` | no | yes | no | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_max_transfer_fee_eur_t3` | `model_frame` | no | yes | no | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `transfer_target_ambiguous_t2` | `model_frame` | no | yes | no | Bookkeeping for the target side. An event that may or may not have happened by the horizon cannot be a label for it; excluding it silently would make the exclusion invisible. |
| `transfer_target_ambiguous_t3` | `model_frame` | no | yes | no | Bookkeeping for the target side. |

### Columns not safe for the model

Not all of these are hazards. Most are keys, provenance or bookkeeping — but every one is named, because "it was obviously not a feature" is how a key ends up in a feature matrix.

| Column | Usage | Why not a feature |
| --- | --- | --- |
| `player_id` | key | Identifier, not a feature. Encoding it would fit player identity rather than player characteristics. |
| `season` | key | Fold key for temporal validation. Not a feature: including it invites the model to extrapolate a time trend it cannot validate. |
| `prediction_date` | key | Metadata. Defines what the row knows. |
| `player_name` | display | Presentation and manual review only. |
| `in_population` | filter | Population filter, set from ASA and never from Transfermarkt match success. |
| `birth_date` | derivation input | Player attribute, stable and knowable well before the prediction date. Used to derive age, not used directly. |
| `team_ids` | reference | Reference only; the multi-club decision is carried by the flags below. |
| `exclude_from_team_adjusted` | filter | Contract with Phase 4: pooled multi-club totals cannot be attributed to one team environment, and ASA publishes no per-club minutes split, so minutes-weighting would invent an attribution. |
| `salary_observed_at` | provenance | Provenance. Asserted <= prediction_date in tests. |
| `salary_team_id` | reference | Reference; team context comes from the performance side. |
| `tm_player_id` | key | Identifier. |
| `mv_observed_at` | provenance | Provenance. Asserted <= prediction_date in tests. |
| `comp_target_observable_t2` | missingness analysis | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `comp_target_observable_t3` | missingness analysis | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `mv_target_observable_t2` | missingness analysis | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `mv_target_observable_t3` | missingness analysis | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `mv_target_lag_days_t2` | missingness analysis | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `mv_target_lag_days_t3` | missingness analysis | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `horizon_reached_t2` | missingness analysis | Structural: distinguishes 'no outcome' from 'outcome not yet due'. |
| `horizon_reached_t3` | missingness analysis | Structural. |
| `target_log_comp_t2` | target | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_comp_doubled_t2` | target | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_log_comp_t3` | target | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_comp_doubled_t3` | target | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_log_mv_t2` | target | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_mv_doubled_t2` | target | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_log_mv_t3` | target | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_mv_doubled_t3` | target | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_any_fee_transfer_t2` | target | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_significant_transfer_t2` | target | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_max_transfer_fee_eur_t2` | target | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_any_fee_transfer_t3` | target | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_significant_transfer_t3` | target | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `target_max_transfer_fee_eur_t3` | target | TARGET. Describes the future by construction and must never enter a feature matrix. Null where the horizon has not been reached or the outcome was not observed; never imputed, because target missingness is itself an outcome (brief sections 12 and 46). |
| `transfer_target_ambiguous_t2` | missingness analysis | Bookkeeping for the target side. An event that may or may not have happened by the horizon cannot be a label for it; excluding it silently would make the exclusion invisible. |
| `transfer_target_ambiguous_t3` | missingness analysis | Bookkeeping for the target side. |

### Columns that describe the future

These exist so target-side missingness can be analysed as an outcome (brief sections 12 and 46) rather than dropped, and — since Phase 4 — because a supervised project needs labels. **None may enter a feature matrix.** Phase 5 inherits that as a hard constraint, and `tests/test_model_frame.py` asserts it on the artifact.

| Column | Purpose |
| --- | --- |
| `comp_target_observable_t2` | Whether a T+2 compensation outcome can be observed. |
| `comp_target_observable_t3` | As above at T+3. |
| `mv_target_observable_t2` | Whether a T+2 market-value outcome can be observed. |
| `mv_target_observable_t3` | As above at T+3. |
| `mv_target_lag_days_t2` | How far past the horizon the T+2 outcome sits. |
| `mv_target_lag_days_t3` | As above at T+3. |
| `target_log_comp_t2` | TRACK 1 PRIMARY. What the player was paid two seasons on. |
| `target_comp_doubled_t2` | TRACK 1 breakout flag at T+2. |
| `target_log_comp_t3` | Track 1 at T+3. |
| `target_comp_doubled_t3` | Track 1 breakout flag at T+3. |
| `target_log_mv_t2` | TRACK 2 PRIMARY. Transfermarkt's valuation two years on. |
| `target_mv_doubled_t2` | TRACK 2 breakout flag at T+2. |
| `target_log_mv_t3` | Track 2 at T+3 — three usable cohorts, reported as secondary. |
| `target_mv_doubled_t3` | Track 2 breakout flag at T+3. |
| `target_any_fee_transfer_t2` | PRIMARY TRANSFER TARGET. The only variant every rolling-origin fold supports (reports/transfer_target_power.md). |
| `target_significant_transfer_t2` | Secondary. Power verdict MARGINAL: 2 of 5 folds. Reported with that verdict attached, never as a headline. |
| `target_max_transfer_fee_eur_t2` | Fee magnitude, CONDITIONAL ON A SALE. Null when none happened: a fee of zero and no transfer are different states. |
| `target_any_fee_transfer_t3` | As at T+2, over three years. |
| `target_significant_transfer_t3` | Secondary. Power verdict MARGINAL. |
| `target_max_transfer_fee_eur_t3` | Fee magnitude at T+3, conditional on a sale. |
| `transfer_target_ambiguous_t2` | Moves that cannot be placed inside or outside the label window. |
| `transfer_target_ambiguous_t3` | As above at T+3. |

## Monetary-feature audit (brief section 20)

Multicollinearity is not leakage, and this table is about the second. The correlation diagnostics section 19 asks for run in Phase 5 against the assembled feature matrix.

| Feature | Economic meaning | Observation date | Available at prediction time | Future information possible | Derived from target | Mathematically dependent on | Safe |
| --- | --- | --- | :---: | :---: | :---: | --- | :---: |
| `base_salary` | Published base salary. | `salary_observed_at` | yes | no | no | `guaranteed_compensation` | yes |
| `guaranteed_compensation` | Base salary plus amortised signing bonuses and acquisition costs — the closest observable proxy for what a club committed to sign the player. | `salary_observed_at` | yes | no | no | `base_salary` | yes |
| `comp_above_max_budget_charge_estimated` | ESTIMATED compensation tier. NOT Designated Player status: TAM buys budget charges down, and 85% of club-seasons exceed the three-DP limit under this flag. | `salary_observed_at` | yes | no | no | `guaranteed_compensation` | yes |
| `market_value_eur` | Last Transfermarkt valuation at or before the prediction date. | `mv_observed_at` | yes | no | no | — | yes |
| `prior_transfers_with_fee_known` | Fee-bearing transfers certainly complete before P. | `prediction_date` | yes | no | no | — | yes |
| `guaranteed_compensation_prev` | What the player was paid a year earlier. | `salary_observed_at` | yes | no | no | — | yes |
| `log_guaranteed_compensation_growth_1y` | One-season log growth in compensation. | `salary_observed_at` | yes | no | no | `guaranteed_compensation`, `guaranteed_compensation_prev` | yes |
| `market_value_eur_prev` | What the player was valued at a year earlier. | `mv_observed_at` | yes | no | no | — | yes |
| `log_market_value_eur_growth_1y` | One-season log growth in market value. | `mv_observed_at` | yes | no | no | `market_value_eur`, `market_value_eur_prev` | yes |
| `target_log_comp_t2` | TRACK 1 PRIMARY. What the player was paid two seasons on. | `prediction_date + 2 years` | no | yes | yes | — | no |
| `target_log_comp_t3` | Track 1 at T+3. | `prediction_date + 3 years` | no | yes | yes | — | no |
| `target_log_mv_t2` | TRACK 2 PRIMARY. Transfermarkt's valuation two years on. | `prediction_date + 2 years` | no | yes | yes | — | no |
| `target_log_mv_t3` | Track 2 at T+3 — three usable cohorts, reported as secondary. | `prediction_date + 3 years` | no | yes | yes | — | no |
| `target_max_transfer_fee_eur_t2` | Fee magnitude, CONDITIONAL ON A SALE. Null when none happened: a fee of zero and no transfer are different states. | `prediction_date + 2 years` | no | yes | yes | — | no |
| `target_max_transfer_fee_eur_t3` | Fee magnitude at T+3, conditional on a sale. | `prediction_date + 3 years` | no | yes | yes | — | no |

### Circularity hazards carried forward

Named in DISCOVERY.md 8.2 and still live. These are not fixed by the point-in-time machinery, because they are not timing problems.

| Hazard | Status after Phase 3 |
| --- | --- |
| Market value → future market value | Unresolved by construction. Transfermarkt anchors each valuation on the previous one, so a model predicting future value from current value is partly modelling Transfermarkt's updating rule. The brief's Model A / Model B split (section 21) exists for this and must be reported honestly. |
| Salary → market value | **Measured.** MLS salaries are public and valuers can read them. Salary adds 0.087 R² over performance on the market-value target and 0.350 on the compensation target — the opposite of the direction the naive contamination story predicts, which relocates the problem to compensation's mechanical persistence rather than dissolving it. See `reports/salary_contamination.md`; the Phase 5 test is pre-registered. |
| Transfer event → subsequent valuation | Unresolved and structural. A transfer causes a revaluation, so "future market value" and "a transfer occurred" are one economic event seen twice, not two independent targets. |
| Salary → future salary | **Quantified.** Compensation is mechanically autocorrelated through contracts and options, which is why the naive previous-salary baseline is strong and must be beaten rather than reported alongside. |

## What the audit does not cover

- **Phase 4 features.** Per-90s, trajectory deltas and team-relative   metrics do not exist yet. Each will need a registry entry, and the   coverage guard will fail until it has one.
- **Target construction.** Targets are built in Phase 4. The panel carries   observability bookkeeping only.
- **Learned parameters.** Imputation values, scalers, encodings,   calibration and thresholds must be fit inside the training window. That   is a Phase 5 obligation and is not testable here.
- **The comparable-player system.** A historical comparable must be chosen   on information available at T; their subsequent trajectory may be shown   but never used as a feature (brief section 36).
