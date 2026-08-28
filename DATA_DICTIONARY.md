# DATA_DICTIONARY.md

**Generated** by `python -m src.features.registry` from the declarations in `src/features/registry.py`. Do not edit by hand — edit the registry, which is also what the leakage audit is rendered from, so the two cannot disagree.

Generated: 2026-08-28T18:39:23+00:00
Panel: `data/processed/prediction_points.parquet`, 47 columns, all declared.

The unit is one **prediction point**: a player, a feature season T, and a prediction date of 1 February of T+1. Every value in the row was knowable on that date unless the Usage column says otherwise.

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
| `is_high_earner_estimated` | derived | guaranteed_compensation > published Maximum Salary Budget Charge for the season | ESTIMATED compensation tier. NOT Designated Player status: TAM buys budget charges down, and 85% of club-seasons exceed the three-DP limit under this flag. | feature |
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
