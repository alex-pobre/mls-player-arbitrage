# DATA_DICTIONARY.md

**Generated** by `python -m src.features.registry` from the declarations in `src/features/registry.py`. Do not edit by hand — edit the registry, which is also what the leakage audit is rendered from, so the two cannot disagree.

Generated: 2026-08-29T02:05:35+00:00

Two tables, both audited here and both guarded: a column in either with no declaration fails the build.

| Table | Columns | What it is |
| --- | ---: | --- |
| `data/processed/prediction_points.parquet` | 47 | The point-in-time raw material. One row per (player, feature season), every monetary value joined as-of the prediction date, nothing derived. |
| `data/processed/model_frame.parquet` | 138 | What Phase 5 fits on: a subset of the panel carried forward unchanged, plus the engineered features and the targets. |

The unit is one **prediction point**: a player, a feature season T, and a prediction date of 1 February of T+1. Every value in the row was knowable on that date unless the Usage column says otherwise — and `target` in that column means the opposite: the value describes the future by construction and must never enter a feature matrix.

## `prediction_points` — the point-in-time panel

| Column | Source | Transformation | Meaning | Usage |
| --- | --- | --- | --- | --- |
| `player_id` | ASA /players | none (native stable ID) | Canonical player identifier; ASA owns identity for this project. | key |
| `season` | ASA /players/xgoals | none | Feature season T. | key |
| `prediction_date` | derived | 1 February of season + 1 | The timestamp every join in this row respects. | key |
| `player_name` | ASA /players | none | Display name. | display |
| `in_population` | derived | minutes_played >= configured threshold | Whether the row meets the modelling inclusion threshold. | filter |
| `birth_date` | ASA /players | parsed to date | Date of birth. | derivation input |
| `age_at_prediction_date` | derived | (prediction_date - birth_date) / 365.25 | Fractional age on the prediction date. | feature |
| `age_at_league_year_end` | derived | (31 Dec of season - birth_date) / 365.25 | Fractional age at the end of the League Year. | feature |
| `nationality` | ASA /players | none | Nationality as ASA records it. | feature |
| `height_cm` | ASA /players | feet+inches converted to centimetres | Listed height. | feature |
| `primary_broad_position` | ASA /players | none | Career-level broad position. | feature |
| `primary_general_position` | ASA /players | none | Career-level position. | feature |
| `general_position` | ASA /players/xgoals | none | Position in season T specifically. | feature |
| `first_observed_mls_season` | ASA /players/xgoals | min(season) over all ASA rows | First season the player appears in MLS performance data. | feature |
| `minutes_played` | ASA /players/xgoals | none | League minutes in season T. | feature |
| `team_id` | ASA /players/xgoals | NULL when the season spans >1 club | Single-club attribution for season T. | feature |
| `team_ids` | ASA /players/xgoals | comma-joined club list | Every club the player appeared for in season T. | reference |
| `n_teams` | ASA /players/xgoals | length of the club list | Number of clubs in season T. | feature |
| `multi_club_season` | derived | n_teams > 1 | Whether season T's totals pool more than one club. | feature |
| `exclude_from_team_adjusted` | derived | multi_club_season OR team_id is null | Whether this row may enter team-adjusted features. | filter |
| `base_salary` | ASA /players/salaries (MLSPA) | as-of join on mlspa_release | Published base salary. | feature |
| `guaranteed_compensation` | ASA /players/salaries (MLSPA) | as-of join on mlspa_release | Base salary plus amortised signing bonuses and acquisition costs — the closest observable proxy for what a club committed to sign the player. | feature |
| `salary_observed_at` | ASA /players/salaries | mlspa_release of the row used | Publication date of the compensation figure in this row. | provenance |
| `salary_staleness_days` | derived | prediction_date - salary_observed_at | Age of the compensation observation at the prediction date. | feature |
| `salary_season` | ASA /players/salaries | season of the row used | Which season the compensation figure describes. | feature |
| `salary_is_for_feature_season` | derived | salary_season == season | Whether the compensation observation describes season T itself. | feature |
| `salary_season_lag` | derived | season - salary_season | How many seasons back the compensation observation is. | feature |
| `salary_team_id` | ASA /players/salaries | club on the salary row | Club recorded against the compensation figure. | reference |
| `comp_above_max_budget_charge_estimated` | derived | guaranteed_compensation > published Maximum Salary Budget Charge for the season | ESTIMATED compensation tier. NOT Designated Player status: TAM buys budget charges down, and 85% of club-seasons exceed the three-DP limit under this flag. | feature |
| `u22_slot_eligible_estimated` | derived | season >= 2021 AND completed age at 31 Dec <= 22 AND season == first_observed_mls_season | ESTIMATED U22 Initiative slot eligibility. Eligibility, not occupancy — slot occupancy is not observable. | feature |
| `tm_player_id` | player_identity_map | crosswalk lookup | Transfermarkt identifier where one was resolved. | key |
| `tm_matched` | player_identity_map | tm_player_id is not null | Whether the player resolved to Transfermarkt. | feature |
| `market_value_eur` | TM player_valuations | as-of join on valuation date | Last Transfermarkt valuation at or before the prediction date. | feature |
| `mv_observed_at` | TM player_valuations | date of the valuation used | When the valuation in this row was published. | provenance |
| `mv_staleness_days` | derived | prediction_date - mv_observed_at | Age of the valuation at the prediction date. | feature |
| `prior_transfers_known` | TM transfers | count of events classified `known` at P | Transfers certainly complete before the prediction date. | feature |
| `prior_transfers_with_fee_known` | TM transfers | as above, restricted to fee > 0 | Fee-bearing transfers certainly complete before P. | feature |
| `prior_transfers_ambiguous` | TM transfers | count of events whose interval straddles P | Events that cannot be placed on either side of the prediction date. | feature |
| `days_since_last_known_transfer` | TM transfers | prediction_date - latest `known` event date | Recency of the last certainly-complete move. | feature |
| `comp_target_observable_t2` | ASA /players/salaries | does a release exist for season T+2 | Whether a T+2 compensation outcome can be observed. | missingness analysis |
| `comp_target_observable_t3` | ASA /players/salaries | does a release exist for season T+3 | As above at T+3. | missingness analysis |
| `mv_target_observable_t2` | TM player_valuations | valuation within tolerance after P+2y | Whether a T+2 market-value outcome can be observed. | missingness analysis |
| `mv_target_observable_t3` | TM player_valuations | valuation within tolerance after P+3y | As above at T+3. | missingness analysis |
| `mv_target_lag_days_t2` | TM player_valuations | days from P+2y to the first valuation after it | How far past the horizon the T+2 outcome sits. | missingness analysis |
| `mv_target_lag_days_t3` | TM player_valuations | days from P+3y to the first valuation after it | As above at T+3. | missingness analysis |
| `horizon_reached_t2` | derived | P + 2 years <= as_of_date | Whether the T+2 horizon falls inside the snapshot. | missingness analysis |
| `horizon_reached_t3` | derived | P + 3 years <= as_of_date | As above at T+3. | missingness analysis |

## `model_frame` — features

82 engineered columns, on top of the panel columns carried forward. Season-T rates are safe because a finished season has a finished box score; trajectory columns are safe because every shift looks backwards and asserts its own row ordering.

| Column | Source | Transformation | Meaning | Usage |
| --- | --- | --- | --- | --- |
| `is_goalkeeper` | ASA /players/xgoals | general_position == 'GK' in season T | Which feature set applies to this row. | feature |
| `shots_p90` | ASA /players/xgoals | value / minutes_played * 90 | Shots per 90. | feature |
| `shots_on_target_p90` | ASA /players/xgoals | value / minutes_played * 90 | Shots on target per 90. | feature |
| `goals_p90` | ASA /players/xgoals | value / minutes_played * 90 | Goals per 90. | feature |
| `xgoals_p90` | ASA /players/xgoals | value / minutes_played * 90 | Expected goals per 90. | feature |
| `key_passes_p90` | ASA /players/xgoals | value / minutes_played * 90 | Passes leading to a shot, per 90. | feature |
| `primary_assists_p90` | ASA /players/xgoals | value / minutes_played * 90 | Primary assists per 90. | feature |
| `xassists_p90` | ASA /players/xgoals | value / minutes_played * 90 | Expected assists per 90. | feature |
| `goals_plus_primary_assists_p90` | ASA /players/xgoals | value / minutes_played * 90 | Combined goal involvements per 90. | feature |
| `xgoals_plus_xassists_p90` | ASA /players/xgoals | value / minutes_played * 90 | Combined expected involvements per 90. | feature |
| `points_added_p90` | ASA /players/xgoals | value / minutes_played * 90 | League points added by the player's goal contributions, per 90. | feature |
| `xpoints_added_p90` | ASA /players/xgoals | value / minutes_played * 90 | Expected points added, per 90. | feature |
| `goals_minus_xgoals_p90` | ASA /players/xgoals | value / minutes_played * 90 | Finishing above expectation, per 90. | feature |
| `primary_assists_minus_xassists_p90` | ASA /players/xgoals | value / minutes_played * 90 | Assisting above expectation, per 90. | feature |
| `shot_accuracy` | ASA /players/xgoals | shots_on_target / shots | Share of shots on target. | feature |
| `xgoals_per_shot` | ASA /players/xgoals | xgoals / shots | Average quality of the chances the player took. | feature |
| `attempted_passes_p90` | ASA /players/xpass | value / minutes_played * 90 | Passing volume per 90. | feature |
| `pass_completion_percentage` | ASA /players/xpass | none (published rate) | Share of passes completed. | feature |
| `xpass_completion_percentage` | ASA /players/xpass | none (published rate) | Completion rate expected given the difficulty of the passes attempted. | feature |
| `passes_completed_over_expected_p100` | ASA /players/xpass | none (ASA's own per-100 normalisation) | Passing above expectation, per 100 passes. | feature |
| `avg_pass_distance_yds` | ASA /players/xpass | none | Mean pass length — a role descriptor, not a quality one. | feature |
| `avg_vertical_pass_distance_yds` | ASA /players/xpass | none | Mean forward progression per pass. | feature |
| `share_team_touches` | ASA /players/xpass | none | Share of his team's touches the player took. | feature |
| `count_games` | ASA /players/xpass | none | Appearances in season T. | feature |
| `ga_dribbling_p90` | ASA /players/goals-added | goals_added_above_avg for the action type, per 90 | Goals added above a positional average through carrying the ball, per 90. | feature |
| `ga_fouling_p90` | ASA /players/goals-added | goals_added_above_avg for the action type, per 90 | Goals added above a positional average through fouls won and conceded, per 90. | feature |
| `ga_interrupting_p90` | ASA /players/goals-added | goals_added_above_avg for the action type, per 90 | Goals added above a positional average through defensive interventions, per 90. | feature |
| `ga_passing_p90` | ASA /players/goals-added | goals_added_above_avg for the action type, per 90 | Goals added above a positional average through passing, per 90. | feature |
| `ga_receiving_p90` | ASA /players/goals-added | goals_added_above_avg for the action type, per 90 | Goals added above a positional average through getting into dangerous positions, per 90. | feature |
| `ga_shooting_p90` | ASA /players/goals-added | goals_added_above_avg for the action type, per 90 | Goals added above a positional average through shooting, per 90. | feature |
| `ga_total_p90` | ASA /players/goals-added | sum of the six action types, per 90 | Total on-ball value added above a positional average, per 90. | feature |
| `team_games_scheduled` | ASA /teams/xgoals | count_games for the club in T | Fixtures the player's club actually played in season T. | feature |
| `available_minutes` | derived | team_games_scheduled * 90 | League minutes the player could have played. | feature |
| `minutes_share_of_available` | derived | minutes_played / available_minutes | Share of his club's league minutes the player was on the pitch for. | feature |
| `team_xgoals_for_p_game` | ASA /teams/xgoals | xgoals_for / count_games | Attacking strength of the side the player played in. | feature |
| `team_xgoals_against_p_game` | ASA /teams/xgoals | xgoals_against / count_games | Defensive weakness of the side the player played in. | feature |
| `team_points_per_game` | ASA /teams/xgoals | points / count_games | League standing of the side, per game. | feature |
| `team_possession_proxy` | ASA /teams/xpass | passes_for / (passes_for + passes_against) | Stand-in for possession share. ASA publishes no possession figure. | feature |
| `xg_plus_xa_share_of_team` | derived | player xgoals_plus_xassists / team xgoals_for | Share of his club's expected goals the player was responsible for. | feature |
| `ga_interrupting_p90_padj` | derived | ga_interrupting_p90 * 0.5 / (1 - team_possession_proxy) | Defensive value added, rescaled to a neutral 50% possession share. | feature |
| `gk_shots_faced_p90` | ASA /goalkeepers/xgoals | value / minutes_played * 90 | Shots faced per 90 — workload, not quality. | feature |
| `gk_goals_conceded_p90` | ASA /goalkeepers/xgoals | value / minutes_played * 90 | Goals conceded per 90. | feature |
| `gk_saves_p90` | ASA /goalkeepers/xgoals | value / minutes_played * 90 | Saves per 90. | feature |
| `gk_xgoals_faced_p90` | ASA /goalkeepers/xgoals | value / minutes_played * 90 | Expected goals of the shots faced, per 90. | feature |
| `gk_goals_minus_xgoals_p90` | ASA /goalkeepers/xgoals | goals_minus_xgoals_gk / minutes * 90 | Shot-stopping against expectation, per 90. NEGATIVE IS GOOD — fewer goals conceded than the shots faced implied. | feature |
| `gk_save_percentage` | ASA /goalkeepers/xgoals | saves / shots_faced | Share of shots faced that were saved. | feature |
| `gk_share_headed_shots` | ASA /goalkeepers/xgoals | none | Share of shots faced that were headers — a defensive-style descriptor of the side in front of him. | feature |
| `gk_ga_claiming_p90` | ASA /goalkeepers/goals-added | goals_added_above_avg for the action type, per 90 | Goalkeeper value added above average through claiming crosses, per 90. | feature |
| `gk_ga_fielding_p90` | ASA /goalkeepers/goals-added | goals_added_above_avg for the action type, per 90 | Goalkeeper value added above average through fielding loose balls, per 90. | feature |
| `gk_ga_handling_p90` | ASA /goalkeepers/goals-added | goals_added_above_avg for the action type, per 90 | Goalkeeper value added above average through handling, per 90. | feature |
| `gk_ga_passing_p90` | ASA /goalkeepers/goals-added | goals_added_above_avg for the action type, per 90 | Goalkeeper value added above average through distribution, per 90. | feature |
| `gk_ga_shotstopping_p90` | ASA /goalkeepers/goals-added | goals_added_above_avg for the action type, per 90 | Goalkeeper value added above average through shot-stopping, per 90. | feature |
| `gk_ga_sweeping_p90` | ASA /goalkeepers/goals-added | goals_added_above_avg for the action type, per 90 | Goalkeeper value added above average through sweeping behind the defence, per 90. | feature |
| `gk_ga_total_p90` | ASA /goalkeepers/goals-added | sum of the six goalkeeper action types, per 90 | Total goalkeeper value added above average, per 90. | feature |
| `seasons_observed_to_date` | derived | count of the player's ASA seasons at or before T | How many seasons of MLS history this row rests on. | feature |
| `is_first_observed_season` | derived | seasons_observed_to_date == 1 | Whether season T is the first MLS season observed for this player. | feature |
| `seasons_since_previous_observation` | derived | season - previous observed season | Gap since the player was last seen in MLS. | feature |
| `career_minutes_to_date` | derived | cumulative minutes over seasons STRICTLY BEFORE T | MLS minutes accumulated before season T. | feature |
| `minutes_played_prev` | model_frame | value at the previous observed season | League minutes in the player's previous observed season. | feature |
| `minutes_played_delta_1y` | model_frame | season T value minus the previous | One-season change in league minutes. | feature |
| `minutes_played_trailing_3y_mean` | model_frame | mean over the 3 observed seasons BEFORE T | Trailing level of league minutes, excluding season T itself. | feature |
| `minutes_share_of_available_prev` | model_frame | value at the previous observed season | Availability in the player's previous observed season. | feature |
| `minutes_share_of_available_delta_1y` | model_frame | season T value minus the previous | One-season change in availability. | feature |
| `minutes_share_of_available_trailing_3y_mean` | model_frame | mean over the 3 observed seasons BEFORE T | Trailing level of availability, excluding season T itself. | feature |
| `xgoals_plus_xassists_p90_prev` | model_frame | value at the previous observed season | Expected goal involvement per 90 in the player's previous observed season. | feature |
| `xgoals_plus_xassists_p90_delta_1y` | model_frame | season T value minus the previous | One-season change in expected goal involvement per 90. | feature |
| `xgoals_plus_xassists_p90_trailing_3y_mean` | model_frame | mean over the 3 observed seasons BEFORE T | Trailing level of expected goal involvement per 90, excluding season T itself. | feature |
| `ga_total_p90_prev` | model_frame | value at the previous observed season | On-ball value added per 90 in the player's previous observed season. | feature |
| `ga_total_p90_delta_1y` | model_frame | season T value minus the previous | One-season change in on-ball value added per 90. | feature |
| `ga_total_p90_trailing_3y_mean` | model_frame | mean over the 3 observed seasons BEFORE T | Trailing level of on-ball value added per 90, excluding season T itself. | feature |
| `passes_completed_over_expected_p100_prev` | model_frame | value at the previous observed season | Passing above expectation in the player's previous observed season. | feature |
| `passes_completed_over_expected_p100_delta_1y` | model_frame | season T value minus the previous | One-season change in passing above expectation. | feature |
| `passes_completed_over_expected_p100_trailing_3y_mean` | model_frame | mean over the 3 observed seasons BEFORE T | Trailing level of passing above expectation, excluding season T itself. | feature |
| `guaranteed_compensation_prev` | model_frame | as-of compensation at the PREVIOUS prediction date | What the player was paid a year earlier. | feature |
| `log_guaranteed_compensation_growth_1y` | derived | log1p(comp at T) - log1p(comp at T-1) | One-season log growth in compensation. | feature |
| `market_value_eur_prev` | model_frame | as-of valuation at the PREVIOUS prediction date | What the player was valued at a year earlier. | feature |
| `log_market_value_eur_growth_1y` | derived | log1p(value at T) - log1p(value at T-1) | One-season log growth in market value. | feature |
| `age_squared` | derived | age_at_league_year_end ** 2 | Quadratic age term. | feature |
| `position_peak_age_estimated` | derived | age band with the highest mean ga_total_p90 among seasons STRICTLY BEFORE T, per position | ESTIMATED peak age for the player's position, as it could have been known at the prediction date. | feature |
| `years_from_position_peak_estimated` | derived | age_at_league_year_end - position_peak_age_estimated | Years either side of the position's estimated peak. | feature |
| `transfer_target_ambiguous_t2` | TM transfers | count of events overlapping (P, P+2y] without being contained by it | Moves that cannot be placed inside or outside the label window. | missingness analysis |
| `transfer_target_ambiguous_t3` | TM transfers | as above over (P, P+3y] | As above at T+3. | missingness analysis |

## `model_frame` — targets

14 columns. **None may enter a feature matrix.** Each is null where the horizon has not been reached or the outcome was not observed, and none is ever imputed: target missingness is an outcome in its own right, not a gap to be filled.

| Column | Source | Transformation | Meaning |
| --- | --- | --- | --- |
| `target_log_comp_t2` | ASA /players/salaries (MLSPA) | log1p(guaranteed compensation for season T+2) | TRACK 1 PRIMARY. What the player was paid two seasons on. |
| `target_comp_doubled_t2` | derived | compensation at T+2 >= 2x compensation at the prediction date | TRACK 1 breakout flag at T+2. |
| `target_log_comp_t3` | ASA /players/salaries (MLSPA) | log1p(guaranteed compensation for season T+3) | Track 1 at T+3. |
| `target_comp_doubled_t3` | derived | compensation at T+3 >= 2x compensation at the prediction date | Track 1 breakout flag at T+3. |
| `target_log_mv_t2` | TM player_valuations | log1p(first valuation within 365d after P+2y) | TRACK 2 PRIMARY. Transfermarkt's valuation two years on. |
| `target_mv_doubled_t2` | derived | valuation at T+2 >= 2x valuation at the prediction date | TRACK 2 breakout flag at T+2. |
| `target_log_mv_t3` | TM player_valuations | log1p(first valuation within 365d after P+3y) | Track 2 at T+3 — three usable cohorts, reported as secondary. |
| `target_mv_doubled_t3` | derived | valuation at T+3 >= 2x valuation at the prediction date | Track 2 breakout flag at T+3. |
| `target_any_fee_transfer_t2` | TM transfers | any fee > 0 move wholly inside (P, P+2y] | PRIMARY TRANSFER TARGET. The only variant every rolling-origin fold supports (reports/transfer_target_power.md). |
| `target_significant_transfer_t2` | TM transfers | any move at or above the configured threshold inside (P, P+2y] | Secondary. Power verdict MARGINAL: 2 of 5 folds. Reported with that verdict attached, never as a headline. |
| `target_max_transfer_fee_eur_t2` | TM transfers | largest fee > 0 inside (P, P+2y] | Fee magnitude, CONDITIONAL ON A SALE. Null when none happened: a fee of zero and no transfer are different states. |
| `target_any_fee_transfer_t3` | TM transfers | any fee > 0 move wholly inside (P, P+3y] | As at T+2, over three years. |
| `target_significant_transfer_t3` | TM transfers | any move at or above the threshold inside (P, P+3y] | Secondary. Power verdict MARGINAL. |
| `target_max_transfer_fee_eur_t3` | TM transfers | largest fee > 0 inside (P, P+3y] | Fee magnitude at T+3, conditional on a sale. |

## Fields deliberately excluded

Listed so the audit can be checked for omissions rather than only for what survived.

| Field | Source | Why excluded |
| --- | --- | --- |
| `market_value_in_eur` | TM players.csv | Present-day snapshot with no observation date. Encodes the target's future directly. Market value comes exclusively from the dated valuations table. |
| `highest_market_value_in_eur` | TM players.csv | Career maximum as of today — close to a labelled answer for the target. |
| `contract_expiration_date` | TM players.csv | Present-day snapshot. Named in DISCOVERY.md 7.1 and the reason the Phase 1 u22_eligible proposal had to be rebuilt without contract timing. |
| `current_club_id / current_club_name` | TM players.csv | Future club membership. |
| `last_season` | TM players.csv | Encodes how long the player remained in coverage — survival. |
| `international_caps / international_goals` | TM players.csv | Career-to-date as of today, with no date to filter on. |
| `season_name` | ASA /players | Full MLS career season list, including seasons after the prediction date. Leaks both survival and continued employment. Dropped at the interim boundary, not left for a later phase to remember. |
| `transfers.market_value_in_eur` | TM transfers | The valuation at transfer date. Near-circular with a fee target, and Transfermarkt revalues in response to transfers. |
| `clubs.domestic_competition_id (as history)` | TM clubs.csv | Each club's present-day competition. Valid as a label today, invalid as a statement about a past season. |

## The identity map

`data/processed/player_identity_map.parquet` — the ASA ↔ Transfermarkt crosswalk that `tm_player_id` and every market-value column are read through. It is not part of the panel, so it has no registry entry above, but the confidence attaching to those columns is decided here.

| Column | Meaning |
| --- | --- |
| `canonical_player_id` | ASA player_id. ASA owns identity; the spine needs no matching. |
| `source` | Which system the row describes -- `asa` or `transfermarkt`. |
| `source_player_id` | The matched identifier, or null. THIS IS THE JOIN KEY: a proposal never populates it, so no downstream join can pick up a candidate no one has accepted. |
| `source_name` | The matched record's name as that source spells it. |
| `matching_method` | The tier that produced the match. `no_match` when none did. |
| `confidence` | Tier confidence, or 1.00 once a reviewer has confirmed the row. |
| `accepted_via` | `auto_tier` if the accept policy merged it, `manual_review` if a human verdict promoted it, empty if it is not a match. |
| `proposed_source_player_id` | A candidate the policy declined to merge. Carried so the pair stays reviewable; never a join key, and cleared once a reviewer decides it either way. |
| `proposed_source_name` | That candidate's name. |
| `proposed_method` | The tier that produced the proposal. |
| `proposed_confidence` | That tier's confidence. |
| `manual_review_flag` | False only for an exact name+DOB agreement or a row a human has already ruled on. |
| `no_match_reason` | Why there is no match. `tier_not_auto_accepted` means a candidate EXISTS and was withheld -- distinct from `no_tm_record_for_dob`, which is absence from the redistribution, and from `manual_review_rejected`. |
| `in_population` | Whether the player meets the >=500-minute frame. Set from ASA, never from match success. |

### Error rate by matching tier

**Do not use a pooled error rate for this table.** The tiers differ by more than an order of magnitude, and the pooled 17.5% first reported in Phase 3 was misleading in both directions: it overstated the risk in the tier carrying almost all the rows and understated it in the small tiers that were nearly all wrong. Which tier produced a row is the only thing that tells you what confidence it deserves.

Measured on a seeded stratified sample of 40 of the 73 non-exact candidates, adjudicated by hand against name, date of birth, nationality, position and height. `data/external/identity_review_adjudications.csv` holds the verdicts and the evidence for each.

| Tier | Merged into the map | Candidates | Decided | Wrong | Error rate | 95% Wilson |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| `name_only_unique` | proposal only | 2 | 1 | 1 | 100.0% | 21%–100% |
| `fuzzy_name_dob` | proposal only | 8 | 4 | 3 | 75.0% | 30%–95% |
| `given_name_only_dob` | proposal only | 16 | 5 | 3 | 60.0% | 23%–88% |
| `token_name_dob` | yes | 42 | 25 | 0 | 0.0% | 0%–13% |
| `name_order_dob` | yes | 5 | 5 | 0 | 0.0% | 0%–43% |
| `exact_name_dob` | yes | 1,219 | not sampled | — | — | zero name+DOB ambiguity across the population (Phase 2) |

A tier marked *proposal only* records its candidate in the `proposed_*` columns and stops. It reaches `source_player_id` only if a reviewer records a `correct` verdict, which is why `accepted_via` exists: it separates rows the machine merged from rows a person did.

### Match rate

| | Matched | Rate | Status |
| --- | ---: | ---: | --- |
| Previous policy (all tiers merged, any shared token) | 1,292 | 69.8% | observed |
| Current policy, before any human verdict | 1,266 | 68.4% | observed |
| After the reviewer's rejections and promotions | 1,269 | 68.6% | observed |
| Less the errors expected in the merged rows nobody reviewed (0.0) | — | 68.6% [68.4%, 68.6%] | estimated |

Of the 1,851 players in the modelling population. The population frame is set from ASA minutes and never from match success — an unmatched player stays in it, with a reason code.

Full derivation, including what the accept policy recovers without any human verdict at all, in `reports/identity_review.md`.
