# PHASE 4 REVIEW — Features & Targets

**Gate question:** *"Are the targets defensible and adequately powered?"*

Short answer: **one of them is not, and it has been dropped rather than
modelled with a caveat.** The rest are defensible, and the review below says
what each one's power actually is rather than reporting a single verdict for
the phase.

---

## 1. What was completed

### 1.1 The two matcher-policy changes the Phase 3 gate ordered

Both implemented before any Phase 4 work began, and reported in §2.

### 1.2 Phase 4 deliverables from the implementation plan

| DISCOVERY §12 item | Status |
| --- | --- |
| Per-90 rates | ✅ 16 outfield columns, plus 7 passing and 10 goals-added |
| Age curves | ✅ age², expanding-window position peak, years from it |
| Trajectory deltas | ✅ 16 columns: lags, one-year deltas, trailing means, career shape |
| Availability | ✅ against the club's own fixture count, not a nominal 34 |
| Team-relative and possession-adjusted metrics | ✅ 6 columns, null for pooled multi-club seasons |
| Separate GK feature set | ✅ 14 columns on their own scale, enforced on the artifact |
| League-strength groundwork | ✅ **none, as a recorded decision** — see §5 |
| Both target tracks (§9.3) | ✅ 16 target columns across Track 1 and Track 2 |
| Transfer-threshold power check | ✅ run **before** the threshold was chosen |

### 1.3 Both gate carry-forwards

| Carry-forward | Where it now lives |
| --- | --- |
| Track 1 must **beat** the previous-salary baseline, 0.087 R² as the reference | METHODOLOGY §15, pre-registered before any model exists |
| `is_high_earner_estimated` is a compensation tier, not a DP proxy | Renamed `comp_above_max_budget_charge_estimated`; binding on brief §35 stated in METHODOLOGY §6.2, the module docstring, DATA_DICTIONARY and MODEL_CARD |

---

## 2. The matcher changes, and the re-reported match rate

Implemented as instructed: the fuzzy and name-only tiers no longer merge, and
the token tier requires a shared surname.

Implementing the surname rule positionally would have rejected four correct
matches, all East Asian names that ASA writes surname-first and the
redistribution writes surname-last. Those are recognised as `name_order_dob` —
the same token multiset in a different order within a date-of-birth block, which
is *stronger* evidence than a single shared token, not weaker.

**Match rate, recomputed under both policies by `identity_review.py` rather than
quoted:**

| Policy | Matched | Rate |
| --- | ---: | ---: |
| Previous (all tiers merge, any shared token) | 1,292 | 69.8% |
| Phase 4 (exact / name-order / shared-surname) | 1,266 | **68.4%** |
| After the reviewer's rejections and promotions | 1,269 | **68.6%** |
| Less errors expected among unreviewed merged rows (0.0) | — | 68.6% [68.4%, 68.6%] |

The previous-policy figure reproduces Phase 3's 69.8% and 1,292 exactly, which
is the check that the comparison is measuring the change and not something else.

**Per-tier error rates, now recorded in `DATA_DICTIONARY.md` beside the identity
map's schema and in METHODOLOGY §8.** The pooled 17.5% is marked superseded
wherever it survives.

| Tier | Merged | Candidates | Decided | Wrong | Error rate | 95% Wilson |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| `name_only_unique` | no | 2 | 1 | 1 | 100.0% | 21–100% |
| `fuzzy_name_dob` | no | 8 | 4 | 3 | 75.0% | 30–95% |
| `given_name_only_dob` | no | 16 | 5 | 3 | 60.0% | 23–88% |
| `token_name_dob` | **yes** | 42 | 25 | 0 | **0.0%** | 0–13% |
| `name_order_dob` | **yes** | 5 | 5 | 0 | **0.0%** | 0–43% |
| `exact_name_dob` | **yes** | 1,219 | not sampled | — | — | zero ambiguity (Phase 2) |

Splitting `given_name_only_dob` out is what makes its 60% visible; under the old
rule it was averaged into the token tier's 8.6%.

**The strongest result here is not the rate.** Held against the 40 adjudications
with every human verdict withheld from the matcher, the accept policy **alone**
withholds all 7 pairs the reviewer judged incorrect and merges 30 of the 33
judged correct. The 3 it withholds are restored by the verdicts already on file.
1.4pp of raw coverage bought a merged set with zero observed errors in 30
decided adjudications, against an estimated ~8 wrong merges retained before.

---

## 3. Files created and modified

| File | Purpose |
| --- | --- |
| `src/features/performance.py` | **New.** Season-T rates, availability, team context, GK set |
| `src/features/trajectory.py` | **New.** Lags, deltas, trailing means, age curve |
| `src/features/targets.py` | **New.** Both tracks |
| `src/features/target_power.py` | **New.** The pre-registered power check |
| `src/features/build_model_frame.py` | **New.** Assembly, collinearity pre-scan |
| `tests/test_features.py` | **New.** 22 unit tests on constructed data |
| `tests/test_model_frame.py` | **New.** 28 tests on the built artifact |
| `src/data/identity.py` | Accept policy, proposal columns, promotion path |
| `src/data/identity_review.py` | Per-tier rates, both-policy match rate |
| `src/utils/naming.py` | `surname_tokens`, `is_name_order_variant` |
| `src/features/registry.py` | Second table audited; 96 new declarations; doc-write guard |
| `src/features/roster_status.py` | Renamed proxy, with the 85% figure as its reason |
| `config/config.yaml` · `config.overlay_off.yaml` | Accept policy, targets, features |
| `METHODOLOGY.md` | §§12–15 new; §6.2 and §8 rewritten |
| `DISCOVERY.md` | §0.3 — three Phase 4 resolutions and two corrections |
| `DATA_DICTIONARY.md` · `LEAKAGE_AUDIT.md` | Regenerated; both tables |
| `README.md` · `MODEL_CARD.md` · `EXECUTIVE_SUMMARY.md` | Phase 4 status and findings |

---

## 4. Tests run

**248 passing**, up from 178 at the Phase 3 gate.

The new tests split deliberately. `test_features.py` checks arithmetic and rules
on constructed data, where a value can be computed by hand: a per-90 rate, a lag
against a known previous season, an age peak on a panel whose curve changes
halfway through. `test_model_frame.py` checks the same properties on the real
artifact, because a rule that holds on six rows of fixture data can still be
wired up wrong.

Three are worth naming:

- **A Spearman scan of every feature against every numeric target**, flagging
  |ρ| > 0.999. A rank correlation of 1.0 survives any monotone transform a
  careless derivation might have applied, so it catches leaks that a Pearson
  check would miss. Nothing found.
- **No lagged column systematically equals the *following* season.** This is the
  failure a `shift(-1)` would produce, and it would otherwise look like a column
  of entirely plausible numbers.
- **The built targets agree exactly with the panel's observability flags** —
  3,500 / 2,588 / 2,341 / 1,946, zero discrepancies in either direction. Phase 3
  decided whether an outcome *could* be observed; Phase 4 built it. They share no
  code, so the agreement is evidence rather than tautology.

The ASA-only tier was run end to end through Phase 4 and produces a complete
Track 1 deliverable: 66.2% `target_log_comp_t2` coverage, identical to the full
build, with Track 2 targets empty as they should be.

---

## 5. Results observed

### 5.1 The €5m transfer target is not powered, and is dropped

DISCOVERY §9.2 raised this before any model existed and left it to a gate. It is
settled here, and settled **before** the threshold was chosen — a power check run
afterwards is a justification, not a test.

Power is measured as the precision with which AUC could be estimated at a
reference value of 0.70 in each rolling-origin test fold (Hanley–McNeil, from
class counts alone), with the ten-events-per-predictor rule bounding the training
side.

| Threshold | Positives | Folds passing | Worst fold | AUC 95% CI there | Predictors supported | Verdict |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| any fee > 0 | 425 | 5/5 | 39 | [0.60, 0.80] | 5 | **PASS** |
| €500k | 264 | 3/5 | 24 | [0.58, 0.82] | 2 | MARGINAL |
| €1m | 193 | 2/5 | 18 | [0.56, 0.84] | 2 | MARGINAL |
| €2m | 132 | 1/5 | 8 | [0.49, 0.91] | 1 | MARGINAL |
| €5m | 70 | 0/5 | 4 | [0.41, 0.99] | 0 | **FAIL** |

Three decisions follow, all recorded in `config/config.yaml` beside the numbers:

1. **€5m will not be modelled.** Its worst fold's interval contains chance and
   its smallest training fold supports zero predictors. This is the failure
   DISCOVERY §9.2 pre-registered a willingness to report.
2. **`target_any_fee_transfer_t2` is the primary transfer target** — the only
   variant every fold supports.
3. **€1m is a secondary**, reported only with its MARGINAL verdict attached.

**This also corrects Phase 1's reasoning, not just its conclusion.** §9.2
preferred €1m because n=156 looked workable. It gives n=193 on the in-window
population and still fails 3 of 5 folds. *n* was the wrong diagnostic: the folds
are what a temporal validation actually uses, and a pooled count hides them.

A second correction: §9.2 quoted a €675k median over all transfers involving
these players. The relevant population is moves **wholly inside a prediction
window**, where the median largest fee is **€790k**.

### 5.2 A selection bug in the transfer target, found in this review

The first Phase 4 build treated a matched player with no rows in the transfers
table as *unobserved* and set his label null. He is a player who did not
transfer, and his label is `False`.

The consequence was not small, and not random. It dropped **1,012 of 2,732
matched rows (37%)**, and a player with no transfer history is
disproportionately homegrown or academy — the group least likely to be sold
abroad. The likeliest negatives were the ones removed.

| Quantity | Read | Is |
| --- | ---: | ---: |
| `target_any_fee_transfer_t2` coverage | 40.0% | **63.5%** |
| … positive rate | 24.7% | **15.6%** |
| `target_significant_transfer_t2` positive rate | 11.2% | **7.1%** |

**Every power verdict in §5.1 survives the correction.** The recovered rows are
all negatives, so the positive counts are unchanged and the AUC intervals narrow
slightly. That the conclusions are stable under a 59% increase in the
denominator is worth more than the conclusions were on their own.

The residual risk is the mirror image and is smaller: if the redistribution omits
a move that happened, that row is now a false negative — a measurement error
rather than a selection effect. It is the one assumption in `targets.py` the data
cannot check, and it is stated as such.

### 5.3 Track 1's coverage advantage is smaller than the phrase that recommended it

DISCOVERY §9.3 recommended Track 1 partly on *"near-complete coverage"*. True of
the feature side — 98.7% of panel rows carry a compensation observation. Not
true of the labels.

| Target | Coverage where the horizon has arrived | Positive rate |
| --- | ---: | ---: |
| `target_log_comp_t2` | 66.2% of 4,302 | — |
| `target_comp_doubled_t2` | 66.2% | 21.0% |
| `target_log_comp_t3` | 52.7% of 3,700 | 35.6% doubled |
| `target_log_mv_t2` | 49.1% of 4,302 | — |
| `target_mv_doubled_t2` | 49.0% | 19.6% |
| `target_log_mv_t3` | 43.0% of 3,700 | 23.5% doubled |
| `target_any_fee_transfer_t2` | 63.5% | 15.6% |
| `target_significant_transfer_t2` | 63.5% | 7.1% |

A compensation figure for season T+2 exists only if the player is still in MLS in
T+2, and a third are not. That missingness is **exit from the league** — an
outcome §46's survivorship work already measures, not a data gap, and not
something to impute. Track 1 remains the better-powered track. It is not the
near-complete one, and the phrase is retired.

### 5.4 Label coverage is strongly non-stationary, and this is a Phase 5 problem

| Feature season | Track 1 label | Track 2 label | Transfer label |
| --- | ---: | ---: | ---: |
| 2015 | 65.9% | 23.3% | 29.6% |
| 2017 | 63.2% | 36.1% | 44.7% |
| 2019 | 68.7% | 55.1% | 64.7% |
| 2021 | 69.4% | 54.1% | 77.4% |
| 2023 | 63.8% | 67.3% | 87.4% |

Track 1's label coverage is roughly flat. **Track 2's nearly triples across the
panel**, and the transfer label's does too, both driven by Transfermarkt
coverage rather than by anything about the players.

This matters for rolling-origin validation specifically: an early training fold
has fewer labels *and* a differently-selected set of labelled players. A fold-level
performance trend would be partly a coverage trend. Flagged for Phase 5 in §7.

### 5.5 The possession adjustment is real but nearly inert

Brief §14 asks for possession-adjusted metrics.
`ga_interrupting_p90_padj` correlates with its unadjusted version at **r =
+0.997**. The reason is measurable: the possession proxy runs 0.39–0.61 with a
standard deviation of 0.038, so the multiplier spans 0.82–1.29 while the
underlying defensive rate varies far more.

The feature is kept — the brief asks for it and the adjustment is correct — but
reporting the correlation is the honest accompaniment, and Phase 5 should not
carry both into a linear model.

### 5.6 One exact duplicate found and removed, three near-duplicates kept

A collinearity pre-scan runs on every build (|r| ≥ 0.95, outfield rows, recorded
in the summary). Brief §19 assigns the audit to Phase 5 against the assembled
matrix; this hands Phase 5 a list rather than a surprise.

`available_minutes` was `team_games_scheduled × 90` — r = 1.000, a deterministic
restatement. **Removed rather than reported.** Shipping one deliberately would be
worse than missing it.

Three pairs remain and are kept with reasons: the possession pair above, and two
minutes pairs (r = 0.984, 0.974) that differ only where fixture counts do — 2020,
and expansion clubs — which is exactly the case the normalisation exists for.

### 5.7 Availability exceeds 1.0, and the first explanation was wrong

`minutes_share_of_available` exceeds 1.0 on 365 of 5,515 population rows, to a
maximum of 1.14. The registry initially blamed extra competitions. Measured
instead: those players made **no more appearances than their club played
fixtures**, so ASA is counting elapsed minutes including stoppage time, and an
ever-present player accumulates slightly more than 90 a match.

**The values are not clipped.** A clip would turn "played every minute of a long
season" into "played every minute", which is the distinction the feature exists
to make.

### 5.8 League strength: still none, now as a setting

Phase 3 established the adjustment is infeasible — zero of 1,036 arrivals and 651
departures have performance observed on both sides, and the fallback is selected
on league standing by the club table's first-tier-only coverage. **No coefficient
is invented and no feature is adjusted for league quality.** Recorded as
`features.league_strength_adjustment: none` and asserted by a test, so its
absence is a decision rather than a gap someone later fills with a guess.

---

## 6. Assumptions made

- **A season-T aggregate needs no as-of join.** A finished season has a finished
  box score. This is safe *because* the prediction date is 1 February of T+1 and
  would be unsafe under a mid-season convention.
- **No transfer record means no transfer.** §5.2. The one assumption here the
  data cannot check.
- **A multi-club season's per-90 rates are still valid**, because they are rates
  over the player's own minutes. Only *team-relative* features are withheld.
- **Passes attempted for and against proxy possession.** ASA publishes no
  possession figure. Named a proxy in the column name and the dictionary.
- **The age peak is estimated from goals-added above average**, coalescing the
  outfield and goalkeeper columns. Both are already benchmarked against their own
  positional average and the search groups by position, so a keeper is only ever
  compared with other keepers.
- **`count_games` from the xpass endpoint is appearances.** Used only as a
  feature, never as an availability denominator.
- **Adjudicated `correct` verdicts may promote a withheld proposal.** This is
  human acceptance, not automatic acceptance, and it is the only route past the
  policy — but it does rest on 40 adjudications by one reviewer.

---

## 7. Unresolved issues and risks

1. **Label coverage is non-stationary and rolling-origin validation is sensitive
   to it** (§5.4). Track 2's label coverage nearly triples across the panel. A
   fold-level performance trend could be a coverage trend. Phase 5 should report
   label coverage per fold alongside every metric, and consider restricting
   Track 2's primary window to the seasons above the coverage bar rather than
   using every fold that exists.
2. **The €1m secondary target is MARGINAL and will be tempting to report as a
   headline.** It is the more interesting question and the weaker measurement.
   The verdict is in config beside the threshold; it needs to stay attached in
   every table it appears in.
3. **Position-specific modelling (brief §23) is underpowered for at least one
   group.** In-population counts: FB 1,039, CB 1,037, W 932, ST 700, DM 595, CM
   536, GK 420, **AM 256**. Eight separate models are not supportable; a pooled
   model with position interactions should be the default, as DISCOVERY §9.4
   proposed, with separate models tested only where n supports it.
4. **27.6% of population rows have no previous season**, so every trajectory
   feature is null for them, and 22.7% have no age-peak estimate. Both are
   informative rather than defective — `is_first_observed_season` explains the
   first — but Phase 5's missing-data handling has to treat them as structural
   rather than imputing.
5. **`log_market_value_eur_growth_1y` is partly a description of Transfermarkt's
   own updating rule**, since each valuation is anchored on the previous one.
   DISCOVERY §8.2 requires the Model A / Model B split precisely here. The
   registry entry carries the warning.
6. **The identity error rates rest on 40 adjudications by one reviewer**, and the
   merged tiers' 0/30 has a Wilson upper bound of 13%. "Zero observed errors" is
   not "zero errors".
7. **2020 remains atypical on five axes** — COVID-shortened, 23 fixtures, one
   MLSPA release, 466 qualifying players, and now a season whose availability
   denominator differs most from its neighbours. Still recommended as a
   documented sensitivity arm.
8. **Every Phase 5 model artifact will need the same treatment.** The registry
   guard covers two tables; a third will need declaring.

---

## 8. Data limitations

Unchanged from Phase 3, plus:

- No injury data, so availability cannot be decomposed into *unavailable* versus
  *not selected*. `minutes_share_of_available` conflates them.
- No possession, no defensive counting stats (tackles, interceptions, duels).
  Goals-added interrupting is the only defensive signal, and it is a value
  estimate rather than a count.
- Penalties are not separable from xG.
- `count_games` is appearances, not starts. A substitute appearance and a start
  are the same event to this data.

---

## 9. Acceptance criteria

| Criterion | Status |
| --- | --- |
| Per-90 rates, not totals | ✅ 16 outfield, 7 passing, 10 goals-added |
| Age curves | ✅ expanding-window peak, null until three prior seasons |
| Trajectory deltas | ✅ 16 columns, every shift through one asserting function |
| Availability | ✅ against the club's own fixtures; the >1.0 case measured and explained |
| Team-relative and possession-adjusted | ✅ 6 columns, withheld for pooled seasons, inertness reported |
| Separate GK feature set | ✅ 14 columns, separation enforced on the artifact |
| League-strength groundwork | ✅ none, as a recorded and tested decision |
| Both target tracks (§9.3) | ✅ 16 columns, coverage reported against the horizon |
| Transfer-threshold power check | ✅ run first; one target dropped on it |
| No target reaches a feature | ✅ asserted on the artifact, including a rank-correlation scan |
| Every new column declared | ✅ 96 declarations; the build fails without them |
| Matcher policy changes from the Phase 3 gate | ✅ both, with the rate re-reported |
| Tiered error rates in the identity documentation | ✅ DATA_DICTIONARY and METHODOLOGY §8 |
| Phase 5 acceptance criterion pre-registered | ✅ METHODOLOGY §15 |
| `comp_above_max_budget_charge_estimated` cannot be read as designation | ✅ renamed; binding on §35 stated |
| ASA-only tier still runs end to end | ✅ complete Track 1 deliverable |
| Tests | ✅ **248 passing** |

**Phase 4 meets its acceptance criteria.**

---

## 10. Gate question: *"Are the targets defensible and adequately powered?"*

**Data engineer.** The part I would point at is that the two tables share no
code for deciding what is observable, and agree exactly — 3,500, 2,588, 2,341,
1,946, zero discrepancies. Phase 3 said what *could* be observed; Phase 4 built
it. Agreement across independent paths is the only kind of evidence I trust
about a dating question. I would also note that the ASA-only tier caught a
document-clobbering bug in the registry for the second time in this project, in
the opposite direction from the first. Running the degraded configuration keeps
paying.

**Data scientist.** Defensible, with one target dropped and one flagged. The
answer I would want challenged is §5.4: label coverage nearly triples across the
panel for Track 2, and rolling-origin validation will read that as a trend if
nobody stops it. That is a real threat to the headline result and it is not
solved here, only named. The result I would defend is §5.2 — a 37% selection
effect found in review, corrected, and the conclusions shown to survive it. A
power check whose verdicts are stable under a 59% change in the denominator is
worth more than one that happened to be right.

**MLS sporting director.** The €5m question is the one I would actually ask —
*will this player be sold for real money?* — and the honest answer is that four
events a season cannot support it. I would rather be told that than shown a
number. What I can use is "will he be sold at all", at a 15.6% base rate with
every fold supporting it, and a fee magnitude modelled separately given a sale.
I would want the €1m result kept out of the summary unless its verdict travels
with it.

**Hiring manager.** Two things read well. The power check was run before the
threshold was chosen, and the write-up says why that ordering matters. And the
review found a bug in its own phase, quantified it at 37% of rows, showed which
direction it biased, and demonstrated the conclusions survived — rather than
fixing it quietly. The thing I would push on is §7.3: eight position models are
in the brief and the data does not support them, and I would want that
disagreement resolved at the Phase 5 gate rather than discovered in the results.

---

## 11. What should be changed before proceeding

1. **Report label coverage per fold alongside every Phase 5 metric**, and decide
   explicitly whether Track 2's primary window starts at 2021 rather than using
   every fold that exists.
2. **Default to a pooled model with position interactions.** Test separate
   position models only where n supports it; AM has 256 rows.
3. **Keep the MARGINAL verdict attached to the €1m target** in every table it
   appears in.
4. **Do not carry both members of a near-duplicate pair into a linear model**;
   the list is in `_model_frame_summary.json`.
5. **Fit the previous-salary baseline first**, before any Track 1 model, per the
   pre-registered criterion in METHODOLOGY §15.

---

**STOP.** Phase 4 is complete and awaits the gate decision.
