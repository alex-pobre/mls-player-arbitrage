# LEAKAGE_AUDIT.md

**Generated** by `python -m src.features.registry`. The declarations live in `src/features/registry.py` beside the code, and a panel column with no declaration fails the build. A leakage audit maintained separately from the panel drifts the moment a column is added, and a drifted audit is worse than none: it reassures a reader about a table that no longer exists.

Generated: 2026-08-28T18:39:23+00:00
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

## Column-level audit

47 declarations covering 47 panel columns; 0 undeclared.

| Column | Available at prediction date | Future information possible | Safe for model | Reason |
| --- | :---: | :---: | :---: | --- |
| `player_id` | yes | no | no | Identifier, not a feature. Encoding it would fit player identity rather than player characteristics. |
| `season` | yes | no | no | Fold key for temporal validation. Not a feature: including it invites the model to extrapolate a time trend it cannot validate. |
| `prediction_date` | yes | no | no | Metadata. Defines what the row knows. |
| `player_name` | yes | no | no | Presentation and manual review only. |
| `in_population` | yes | no | no | Population filter, set from ASA and never from Transfermarkt match success. |
| `birth_date` | yes | no | no | Player attribute, stable and knowable well before the prediction date. Used to derive age, not used directly. |
| `age_at_prediction_date` | yes | no | **yes** | Player attribute, stable and knowable well before the prediction date. |
| `age_at_league_year_end` | yes | no | **yes** | Player attribute, stable and knowable well before the prediction date. |
| `nationality` | yes | no | **yes** | Player attribute, stable and knowable well before the prediction date. |
| `height_cm` | yes | no | **yes** | Player attribute, stable and knowable well before the prediction date. Missing for 4.9% of the population. |
| `primary_broad_position` | yes | no | **yes** | Player attribute, stable and knowable well before the prediction date. |
| `primary_general_position` | yes | no | **yes** | Player attribute, stable and knowable well before the prediction date. |
| `general_position` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. Preferred over the career-level field, which is a present-day summary. |
| `first_observed_mls_season` | yes | no | **yes** | Backward-looking. Distinct from ASA's season_name career list, which is forward-looking and is dropped at the interim boundary. |
| `minutes_played` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. |
| `team_id` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. NULL rather than a guessed first element. |
| `team_ids` | yes | no | no | Reference only; the multi-club decision is carried by the flags below. |
| `n_teams` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. |
| `multi_club_season` | yes | no | **yes** | Season T aggregate, complete before the 1 February T+1 prediction date. Would be unsafe under a mid-season prediction convention. Carried as a feature per the Phase 3 decision. |
| `exclude_from_team_adjusted` | yes | no | no | Contract with Phase 4: pooled multi-club totals cannot be attributed to one team environment, and ASA publishes no per-club minutes split, so minutes-weighting would invent an attribution. |
| `base_salary` | yes | no | **yes** | Joined as-of against the prediction date; the observation's own date and staleness travel with it and are asserted non-negative in tests. |
| `guaranteed_compensation` | yes | no | **yes** | Joined as-of against the prediction date; the observation's own date and staleness travel with it and are asserted non-negative in tests. |
| `salary_observed_at` | yes | no | no | Provenance. Asserted <= prediction_date in tests. |
| `salary_staleness_days` | yes | no | **yes** | A stale figure is a materially different feature from a fresh one, so the difference is exposed rather than hidden. |
| `salary_season` | yes | no | **yes** | Asserted never greater than `season`: a T+1 salary reaching a season-T row is the exact failure the event-grained salary table prevents. |
| `salary_is_for_feature_season` | yes | no | **yes** | Informative: a player absent from the final season-T release carries an older figure, which is genuinely what a club knew. |
| `salary_season_lag` | yes | no | **yes** | As above. |
| `salary_team_id` | yes | no | no | Reference; team context comes from the performance side. |
| `is_high_earner_estimated` | yes | no | **yes** | Threshold is a published league figure with a named source per season, not a quantile of our own salary distribution. |
| `u22_slot_eligible_estimated` | yes | no | **yes** | Uses only age and first observed MLS season. The Phase 1 proposal to use contract timing was unusable: contract history does not exist and contract_expiration_date is banned. |
| `tm_player_id` | yes | no | no | Identifier. |
| `tm_matched` | yes | no | **yes** | Carried as an OBSERVED COVARIATE, never as a population filter. Phase 2 showed match status is informative: players who leave MLS are 14.6pp less likely to be matched. |
| `market_value_eur` | yes | no | **yes** | Joined as-of against the prediction date; the observation's own date and staleness travel with it and are asserted non-negative in tests. Sourced exclusively from the dated valuations table, never from players.csv's undated market_value_in_eur. |
| `mv_observed_at` | yes | no | no | Provenance. Asserted <= prediction_date in tests. |
| `mv_staleness_days` | yes | no | **yes** | Point-in-time carry-forward raises coverage above the naive 'valued in year T' measure; this column is what stops that being mistaken for extra information. |
| `prior_transfers_known` | yes | no | **yes** | Window-boundary dates are expanded into intervals first; only events whose whole interval precedes P are counted. |
| `prior_transfers_with_fee_known` | yes | no | **yes** | As above. Fee = 0 conflates free, loan and undisclosed; no transfer_type column exists to separate them. |
| `prior_transfers_ambiguous` | yes | no | **yes** | Counted, excluded from the known totals, and exposed so the exclusion is visible rather than implicit. |
| `days_since_last_known_transfer` | yes | no | **yes** | Joined as-of against the prediction date; the observation's own date and staleness travel with it and are asserted non-negative in tests. |
| `comp_target_observable_t2` | no | yes | no | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `comp_target_observable_t3` | no | yes | no | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `mv_target_observable_t2` | no | yes | no | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `mv_target_observable_t3` | no | yes | no | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `mv_target_lag_days_t2` | no | yes | no | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `mv_target_lag_days_t3` | no | yes | no | Bookkeeping for the missingness analysis. Describes whether a FUTURE outcome exists, so it must never enter a feature matrix. |
| `horizon_reached_t2` | yes | no | no | Structural: distinguishes 'no outcome' from 'outcome not yet due'. |
| `horizon_reached_t3` | yes | no | no | Structural. |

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

### Columns that describe the future

These exist so target-side missingness can be analysed as an outcome (brief sections 12 and 46) rather than dropped. **None may enter a feature matrix**, and Phase 4 inherits that as a hard constraint.

| Column | Purpose |
| --- | --- |
| `comp_target_observable_t2` | Whether a T+2 compensation outcome can be observed. |
| `comp_target_observable_t3` | As above at T+3. |
| `mv_target_observable_t2` | Whether a T+2 market-value outcome can be observed. |
| `mv_target_observable_t3` | As above at T+3. |
| `mv_target_lag_days_t2` | How far past the horizon the T+2 outcome sits. |
| `mv_target_lag_days_t3` | As above at T+3. |

## Monetary-feature audit (brief section 20)

Multicollinearity is not leakage, and this table is about the second. The correlation diagnostics section 19 asks for run in Phase 5 against the assembled feature matrix.

| Feature | Economic meaning | Observation date | Available at prediction time | Future information possible | Derived from target | Mathematically dependent on | Safe |
| --- | --- | --- | :---: | :---: | :---: | --- | :---: |
| `base_salary` | Published base salary. | `salary_observed_at` | yes | no | no | `guaranteed_compensation` | yes |
| `guaranteed_compensation` | Base salary plus amortised signing bonuses and acquisition costs — the closest observable proxy for what a club committed to sign the player. | `salary_observed_at` | yes | no | no | `base_salary` | yes |
| `is_high_earner_estimated` | ESTIMATED compensation tier. NOT Designated Player status: TAM buys budget charges down, and 85% of club-seasons exceed the three-DP limit under this flag. | `salary_observed_at` | yes | no | no | `guaranteed_compensation` | yes |
| `market_value_eur` | Last Transfermarkt valuation at or before the prediction date. | `mv_observed_at` | yes | no | no | — | yes |
| `prior_transfers_with_fee_known` | Fee-bearing transfers certainly complete before P. | `prediction_date` | yes | no | no | — | yes |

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
