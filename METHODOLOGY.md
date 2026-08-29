# METHODOLOGY.md

**MLS Player Arbitrage — methodology of record**

Status after **Phase 3** (panel construction, leakage audit, feature registry).
Sections covering feature engineering, targets, modelling, validation and
uncertainty are marked *Phase 4+* and are deliberately empty: this project does
not describe methods it has not implemented.

Every empirical figure in this document is reproducible from committed code.
The command that regenerates each is named beside it.

---

## 1. The unit of analysis

The modelling unit is a **prediction point**: one player, one feature season
`T`, and one prediction date.

```
data/processed/prediction_points.parquet
    7,495 player-seasons · 2,534 players · seasons 2015–2025 · 47 columns
    5,515 rows in the modelling population (≥500 minutes)
```

Built by `python -m src.features.panel`. Every column is declared in
`src/features/registry.py` and documented in
[DATA_DICTIONARY.md](DATA_DICTIONARY.md); the leakage verdict for each is in
[LEAKAGE_AUDIT.md](LEAKAGE_AUDIT.md). Both documents are generated from that
registry, so they cannot disagree with the panel.

---

## 2. Prediction-date convention

**Prediction date = 1 February of year T+1.**

Phase 1 proposed this and recorded it as an untested assumption. Phase 3 tested
it against four independent calendars rather than adopting it.
(`python -m src.features.validate_prediction_date` →
`reports/prediction_date_validation.md`.)

### 2.1 What the calendars say

**MLSPA compensation releases — holds in every season.** The final release for
season T precedes 1 February of T+1 by between 62 and 152 days across all
eleven panel seasons. A club could have read it.

**Transfermarkt valuation batches — holds from 2016, fails in 2015.** From 2016
onward a large late-autumn batch sits 45–85 days before the prediction date. In
2015 there is no such batch: the last valuation before 2016-02-01 is a median
**337 days** old, and the largest batch within 180 days covers two players.
This is recorded as a per-season deviation rather than averaged into a
reassuring mean. It does not bind in practice, because Track 2's window starts
at T = 2021 for coverage reasons anyway, but a 2015 Track 2 sensitivity arm
would be reading year-old valuations and must say so.

**MLS Primary Transfer Window — holds in every sourced season, and this is what
makes the convention a *recruitment* date rather than an arbitrary cutoff:**

| Feature season | Prediction date | MLS Primary Window | Position of the prediction date |
| --- | --- | --- | --- |
| 2016–2021 | 2017-02-01 … 2022-02-01 | opens 7–14 Feb (10 Mar in COVID-shifted 2021) | before the window opens |
| 2022–2025 | 2023-02-01 … 2026-02-01 | opens 26–31 Jan | 1–6 days inside the window |

In every season a club could still act on the conclusion. Window dates are
individually sourced in `config/config.yaml` with a citation per year; 2016's
primary window could not be sourced and is marked `confidence: inferred`,
falling back to the widest observed close.

**Verdict: the convention holds, per season, with one documented exception
(2015 valuation staleness).** It is not assumed and it is not uniform by
assertion — it was checked and the one place it fails is named.

### 2.2 What the convention forbids

The 1-February date is only defensible because season-T aggregates are complete
by then. Any later move to mid-season prediction invalidates every
season-complete feature at once — including `goals_added_above_avg`, which is
centred on the season's league mean and therefore unknowable until the season
ends.

---

## 3. Window-boundary transfer dating

Transfermarkt rounds a large share of transfers to a transfer-window boundary.
The stamped date is then a marker for "somewhere in this window", not an event
date — and a single timestamp cannot decide whether such an event preceded a
prediction date.

### 3.1 The two boundaries are not the same kind of date

**`01-01` opens a window.** The MLS Primary Transfer Window it opens stayed open
until late April or later in every season on record. A transfer stamped
`01-01` of year Y could have happened on 2 January or on 20 April, so at a
1 February prediction date **it is not knowable**.

**`12-31` closes a calendar year.** MLS player contracts run to 31 December, so
the stamp marks a departure whose effective date *is* that day. At a 1 February
prediction date one month later, **it is knowable**.

The data corroborates the split rather than merely permitting it. Of 145 MLS
outbound moves stamped `12-31`, **zero** carry a fee — the signature of
contract expiries and free departures. Of 114 stamped `01-01`, **32 carry a
fee** (28%), close to the 26% rate among day-precision moves — these are real
negotiated sales, which is exactly why they cannot be dismissed.

### 3.2 The rule

Each transfer becomes a plausible interval `[event_earliest, event_latest]`
(`src/features/pit.py`), then is classified against each prediction date:

| Class | Condition | Treatment |
| --- | --- | --- |
| `known` | `event_latest ≤ P` | Contributes to feature-side history counts |
| `future` | `event_earliest > P` | Available to the target side |
| `ambiguous` | interval straddles `P` | Counted, excluded from both, reported |

Ambiguous events are never guessed at. Calling them known would import
information a club may not have had; calling them future would assert an event
had not occurred when it may have. **Cost measured: 1–19 MLS outbound moves per
prediction date, of which 0–8 carry a fee.** Small, and now a stated number
rather than an unexamined one.

Where a year's window could not be sourced, the fallback close is the widest
observed across 2015–2026. That is deliberately conservative: a wider window
can only move an event from `known` to `ambiguous`, never the reverse, so the
fallback can never manufacture knowledge.

---

## 4. Point-in-time joins

Nothing is joined by season key. Every monetary observation is joined **as-of**
the prediction date and arrives with two companions:

- `*_observed_at` — the date of the observation actually used;
- `*_staleness_days` — how old it was at the prediction date.

Without the second column, a valuation published six weeks before the
prediction date and one carried forward for fourteen months would be
indistinguishable in the feature matrix. Measured medians: compensation 62–152
days, market value 45–85 days from 2016 and 337 days in 2015.

**A consequence worth stating plainly.** Point-in-time carry-forward raises
market-value coverage above the Phase 2 "valued during calendar year T" measure
— 2024 goes from 78.8% to 87.3% over the ≥500-minute population. That is a gain
in *realism*, not in information: a club really would have had a valuation on
file. The staleness column is what stops the two being confused.

---

## 5. Multi-club seasons

ASA pools a player's entire season into one row even when he played for several
clubs (200 such rows in the panel; 253 across 2013–2026). Those performance
totals are pooled across clubs and ASA publishes no per-club minutes split.

**Decision:** carry `multi_club_season` as a feature, keep the rows in the
panel, and exclude them from **team-adjusted features specifically** via an
explicit `exclude_from_team_adjusted` column that Phase 4 inherits as a
contract.

**Rejected alternatives, and why:**

- *Drop the rows.* Mid-season movers are not a random subset — they are
  disproportionately players whose situation changed, which is precisely the
  population a recruitment tool cares about.
- *Minutes-weight across clubs.* This invents an attribution the source grain
  does not support. ASA does not publish how the minutes split, so any weighting
  would be a fabricated number wearing the costume of a measured one.

`team_id` is left NULL for these rows rather than set to the first element of
the club list; the list order is not documented as chronological.

---

## 6. Roster-status proxies

Historical DP / U22 / Homegrown designation is not available as structured data
(DISCOVERY.md §6). Two proxies are derived, both from observable dated fields,
both carrying a mandatory `_estimated` suffix.

### 6.1 `u22_slot_eligible_estimated`

Phase 1 proposed deriving U22 eligibility from *"age + contract timing"* while
simultaneously banning `contract_expiration_date` as a present-day snapshot and
recording that contract history does not exist. A field cannot be derived from
an input the project has forbidden itself. Phase 3 rebuilt it:

```
season ≥ 2021                                   (the Initiative's first season)
AND completed age at 31 December of the season ≤ 22
AND season == the player's first observed MLS season
```

The published rule requires a first MLS contract; contract records do not exist,
so that condition is approximated by the player's first appearance in the ASA
performance data. That is **backward-looking** and therefore legitimate — the
field the project banned is ASA's **forward-looking** career-season list, which
is a different object and is dropped at the interim boundary.

Age is evaluated in *completed years* at 31 December, matching the published
League Year convention. Using fractional age instead excludes almost everyone
born before 31 December of the qualifying year; a test caught exactly that, and
the correction moved the flag from 348 to 505 player-seasons.

**What it is not.** It is *eligibility*, not occupancy. Whether a club actually
used a U22 slot is unobservable. 14 player-seasons are flagged both U22-eligible
and high-earning — Almada, Brenner, Talles Magno, Facundo Torres among them.
That is not a contradiction: it is the visible boundary between two roster
mechanisms, since a club may sign a ≤22-year-old on a first MLS contract as a
Young Designated Player instead of through a U22 slot.

### 6.2 `comp_above_max_budget_charge_estimated`

Guaranteed compensation above the season's **published Maximum Salary Budget
Charge** — a league figure transcribed into `config/config.yaml` with a named
source per season, never interpolated and never a quantile of our own salary
distribution. A season with no sourced figure yields null rather than a guess.

Validated in both directions:

| Check | Result |
| --- | --- |
| Recall on 20 hand-checked Designated Players (public record) | **100%** |
| Club-seasons exceeding the league's three-DP limit | **236 of 277 (85%)**, up to 11 in one club-season |

The recall figure says the flag fires when it should. The over-identification
figure says what it actually measures. Targeted Allocation Money buys a
player's budget charge down below the maximum, and guaranteed compensation is
not a budget charge, so **this is a compensation tier and not a DP proxy.**

**The field was renamed in Phase 4, at the gate's instruction.** It was
`is_high_earner_estimated` through Phase 3. That name was accurate and still
too easy to promote in a sentence: "high earner" invites a reader to supply the
league's own word for a high earner, and the `_estimated` suffix does not stop
them. The name now states the arithmetic — compensation above the maximum
budget charge — so the sentence that misuses it has to misuse it visibly.

**Binding on §35 and on every later phase.** The MLS-specific analysis (brief
§35) must not treat this field as designation. A flag that fires on 85% of
club-seasons above a three-player limit is not identifying three players; using
it to count Designated Players, to estimate DP spend, or to describe a club's
roster construction would misdescribe five sixths of the clubs in the panel.
What it supports is a compensation-tier split, which is what it measures.

---

## 7. Missingness

`python -m src.features.missingness` → `reports/missingness.md`.

**Missingness is informative and is never imputed as random.** Over the
≥500-minute population, players with no market value at the prediction date are
a systematically different group: median age 28.2 against 27.1, median minutes
1,521 against 1,891, median guaranteed compensation $201,614 against $443,750,
and 17.4% flagged high-earning against 35.0%.

**Target-side missingness is itself an outcome.** Only 66.2% of T+2 and 52.7%
of T+3 prediction points whose horizon has been reached have an observable
compensation outcome. Losing that outcome means leaving MLS — which is an
outcome, not the absence of one. Those who lose it are two years older with
roughly 500 fewer minutes.

**Carried forward:** `tm_matched` and valuation presence travel as observed
covariates, never as filters; every Track 2 result is reported on both the full
ASA frame and the matched subset; Track 1 runs as the control.

### 7.1 The inclusion threshold, settled

Phase 1 chose ≥500 minutes for discovery convenience and recorded that the real
threshold should be set from evidence in Phase 3. Swept 0–1,800 minutes:

- Dropping to 270 adds 661 rows that are both less observed *and* less likely to
  have a future outcome — the worst combination for a panel that already has an
  informative-missingness problem.
- Raising to 900 buys about 2pp of market-value coverage for 17% of the panel,
  and does it by discarding exactly the squad players a recruitment tool exists
  to look at.

**≥500 minutes stays, now as an evidenced choice.** Phase 5 should run the
neighbouring values as a robustness arm (brief §34) rather than re-litigate the
default.

---

## 8. Entity resolution and its measured error rate

Phase 2 built the crosswalk; Phase 3 measured how much of it is right; Phase 4
changed the matcher on the strength of the measurement.

`python -m src.data.identity_review` → `reports/identity_review.md`, and the
per-tier table is carried into `DATA_DICTIONARY.md` beside the identity map's
schema.

A seeded stratified sample of 40 of the 73 non-exact candidates was adjudicated
by hand, with the evidence for each verdict recorded in
`data/external/identity_review_adjudications.csv`. Three uncertain pairs were
checked against external sources rather than guessed.

### The pooled rate was the wrong summary

Phase 3 reported a pooled **17.5%** (7/40). That figure is not used here and
should not be quoted: it overstates the risk in the tier carrying almost every
row and understates it in the small tiers that were nearly all wrong. The tiers
differ by more than an order of magnitude, so the rate a reader needs is the one
attaching to the tier that produced the row in front of them.

| Tier | Merged | Candidates | Decided | Wrong | Error rate | 95% Wilson |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| `name_only_unique` | proposal only | 2 | 1 | 1 | 100.0% | 21%–100% |
| `fuzzy_name_dob` | proposal only | 8 | 4 | 3 | 75.0% | 30%–95% |
| `given_name_only_dob` | proposal only | 16 | 5 | 3 | 60.0% | 23%–88% |
| `token_name_dob` | yes | 42 | 25 | 0 | 0.0% | 0%–13% |
| `name_order_dob` | yes | 5 | 5 | 0 | 0.0% | 0%–43% |
| `exact_name_dob` | yes | 1,219 | not sampled | — | — | zero name+DOB ambiguity across the population (Phase 2) |

The failures had a shape, and it is the shape the tiers are now cut along:
**every wrong token match shared only a given name** — David Mateos/David Luiz,
Jordy Delem/Jordy Kamba Kalonga, Jeffrey Gal/Jeffrey Ket — while all 32 correct
ones shared a surname. The fuzzy failures come from the similarity function
itself: single-letter initials and prefix matching score "a j cochran"/"junior
alonso" and "marc pelosi"/"marcao" at 1.000.

### What changed in Phase 4

Two matcher-policy changes, both stated in `config/config.yaml` rather than
buried in code, and both traceable to a row of the table above.

1. **`fuzzy_name_dob` and `name_only_unique` no longer merge.** At 75% and 100%
   error they are not coverage. They now record their candidate in the
   `proposed_*` columns with `source_player_id` left null, so nothing downstream
   joins on them and the pair stays in the review queue with its evidence.
2. **`token_name_dob` requires a shared *surname*** — a token in a non-leading
   position on both sides — not any shared significant token. Candidates that
   share only a given name became their own tier, `given_name_only_dob`, also
   proposal-only. Splitting them out is what makes the 60% error rate above
   visible; under the old rule it was averaged into the token tier's 8.6%.

A purely positional surname rule would have rejected four correct matches, all
East Asian names that ASA writes surname-first and the redistribution writes
surname-last. Those are recognised as `name_order_dob`: the same token multiset
in a different order, within the same date-of-birth block. Requiring *every*
token to appear on both sides is stricter than any single-token rule, not looser.

**A human verdict is the only route past the policy.** A `correct` adjudication
promotes a proposal into a match, stamped `accepted_via = manual_review`; an
`incorrect` verdict demotes a match to `no_match` with reason
`manual_review_rejected`. Rejections are applied to the artifact, not merely
reported.

### Does the policy find what the humans found?

Held against the 40 adjudications with every human verdict withheld from the
matcher, the accept policy **alone** withholds all 7 pairs the reviewer judged
incorrect, and merges 30 of the 33 judged correct. The 3 it withholds — Guly do
Prado/Guly, Mamadou Fall/Mamadou Mbacke, Dominic Iankov/Dominik Yankov — are
restored by the verdicts already on file. Two of them share only a given name
and the third is a transliteration variant, so a rule that admitted them would
also have admitted the errors; they are the price of the policy, and a reviewer
already paid it.

### The match rate, recomputed

Both policies are run by `identity_review.py` on the same data, so this is a
measurement rather than a comparison with a figure quoted from an earlier phase.
Human verdicts are excluded from the first two rows so the comparison isolates
the rule change.

| Quantity | Matched | Rate | Status |
| --- | ---: | ---: | --- |
| Previous policy — all tiers merge, any shared token counts | 1,292 | 69.8% | observed |
| Phase 4 policy — exact / name-order / shared-surname | 1,266 | **68.4%** | observed |
| After the reviewer's rejections and promotions | 1,269 | 68.6% | observed |
| Less errors expected in the merged rows nobody reviewed (0.0) | — | 68.6% [68.4%, 68.6%] | estimated |

Of 1,851 players in the modelling population. The change costs **1.4pp** of raw
coverage and buys a merged set with **zero** observed errors across 30 decided
adjudications, against an estimated 8 wrong merges retained under the old rule.
The corrected estimate now coincides with the observed rate because the residual
is zero; the interval's lower bound is driven by the Wilson upper bound on 0/25
and 0/5, not by any error actually seen.

The population frame is set from ASA minutes and never from match success — an
unmatched player stays in the population, with a reason code.

---

## 9. League-strength adjustment: what is and is not feasible

`python -m src.features.league_strength_scope` →
`reports/league_strength_scope.md`.

Brief §15 prefers a league-strength adjustment estimated from player performance
before and after transfers. **That estimator has no input here.** 1,036 panel
players arrived from outside MLS and **0** have a pre-entry performance
observation; 651 left and **0** have a post-exit one. Every performance source
in the project is MLS-scoped: ASA serves MLS only, FBref is inaccessible,
StatsBomb open data covers MLS 2023 alone, and Transfermarkt carries no
performance metrics. The overlap is empty by construction, not thin by accident.

**The fallback is worse than thin, and this is the part that matters.**
Stratifying by the counterpart's league label would seem safe. It is not: the
CC0 club table covers 31 first-tier competitions and nothing else, so 50.7% of
inbound and 37.5% of outbound moves have **no counterpart-league label at
all** — and *which* moves lose their label is decided by league standing, the
exact quantity the adjustment sets out to estimate. A player arriving from
Ligue 1 is labelled; one arriving from USL Championship, a Scandinavian second
tier or an academy is not. Any ordering estimated from the available labels
would partly be an artefact of the source's coverage choices.

Two further defects compound it: the label is each club's *present-day*
competition with no dated club-to-competition table to correct it, and 69% of
clubs carry the most recent `last_season` — the same pruning signature Phase 2
found in the player table.

**Conclusion.** No league-strength coefficient will be published. Brief §15 also
says *"Do not invent arbitrary league coefficients"*; where its two instructions
conflict, that is the one this project follows.

**What §35's "players entering MLS" analysis can still support:** comparing
MLS-observable outcomes for arrivals against incumbents, entirely within the ASA
spine; arrival and departure counts as descriptive context; an
`arrived_from_outside_mls` indicator with the origin label used only where it
resolves and its missingness carried as its own category. **Not** supported: any
claim that one origin league produces better MLS outcomes than another, and any
adjustment of a value or projection for "league quality".

---

## 10. Salary economics and the contamination problem

Brief §32 asks whether salary carries information about future player value
beyond on-field performance. DISCOVERY.md §8.2 flagged why a positive answer
would be hard to read: **MLS salaries are public.** The MLSPA publishes every
player's compensation twice a year and Transfermarkt's valuers can read it, so
"salary predicts market value" may say nothing about the player.

`python -m src.features.salary_contamination` →
`reports/salary_contamination.md`. **Descriptive diagnostic, not a validated
model result.**

Track 1's target is future MLSPA compensation, which no Transfermarkt valuer
touches. Track 2's is future market value, which they set outright. On held-out
seasons:

| Track | Partial ρ (salary, target \| performance) | Incremental R² |
| --- | ---: | ---: |
| Track 1 — compensation (clean) | 0.73 | 0.350 |
| Track 2 — market value (contaminated) | 0.40 | 0.087 |

**The observed pattern is the opposite of what the naive contamination story
predicts.** If salary predicted market value mainly because valuers read the
salary guide, its contribution should be largest on the market-value target. It
is 4× larger on the compensation target instead.

That does not clear salary; it relocates the problem. Track 1's increment is
inflated by a confound of its own — compensation is mechanically autocorrelated
through contracts, options and raises negotiated up from the previous figure.
The clean arm is dirty in a different way, so the ratio between the arms cannot
be read as a contamination share.

What the pair does establish is a **ceiling**: salary adds 0.087 R² over
performance on the market-value target *in total*. Whatever share of that is
valuers reading the salary guide, the whole quantity is too modest for a strong
§32 claim in either direction.

**Pre-registered Phase 5 test**, fixed before any modelling result is visible:
identical rolling-origin folds and preprocessing across both targets and both
arms; fold-level reporting, never a mean across Track 2's too-few folds; a third
arm on Track 1 controlling for previous compensation to isolate persistence; and
the §32 answer reported as a range bounded by the two tracks with the
contamination direction named.

This limitation appears in [MODEL_CARD.md](MODEL_CARD.md) and
[EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md) as well as here. A limitation that
lives only in the methodology document is a limitation nobody reads.

---

## 11. Dual-track target design

Accepted at the Phase 1 gate; unchanged.

**Track 1 — compensation progression (statistical backbone).** Near-complete
coverage from 2015, 8–9 cohorts, an explicit publication date on every figure,
denominated in the currency an MLS club actually spends. Weaknesses: roster
mechanics distort compensation, it is sticky within contracts, and it measures
*cost* rather than resale value.

**Track 2 — market value and transfer outcome (headline, coverage-limited).**
What the brief asks for and what a sporting director recognises. Three cohorts
at T+3 and four at T+2 after the Phase 2 coverage correction, ~69% entity
resolution, non-random missingness, and every circularity hazard in §10.

**Track 3 — agreement analysis.** Do the two tracks rank the same players, and
where they diverge, why? This is a contribution rather than a workaround, and it
serves brief §32 and §49 directly.

**The Track 2 characterisation, carried verbatim into the executive summary:**
Track 2 remains the headline framing a sporting director recognises, but it is
**closer to a well-instrumented case study than to a robustly validated model**,
and the write-up says so plainly.

---

## 12. Feature engineering

`python -m src.features.build_model_frame` → `data/processed/model_frame.parquet`.

**Two tables, deliberately.** `prediction_points` is the point-in-time raw
material and is not rebuilt when a feature idea changes; `model_frame` is that
table plus 80 engineered features and 16 targets. The dating discipline every
later phase depends on lives in the first table, and keeping it there means no
feature experiment can put it at risk. Both are coverage-guarded: a column in
either with no registry entry fails the build.

### 12.1 What is built

| Family | Columns | Note |
| --- | ---: | --- |
| Outfield per-90 rates and ratios | 16 | Rates, never totals — a total is minutes in disguise |
| Passing | 7 | ASA's `p100` normalisation kept as published |
| Goals added above average | 10 | Above average, not raw; that benchmark is what makes a centre-back's passing comparable to a winger's |
| Availability | 2 | Denominated by the club's own fixture count, not a nominal 34 |
| Team context and possession | 6 | Null for a pooled multi-club season |
| Goalkeeper set | 14 | A separate scale, not a special case |
| Career shape and trajectory | 16 | Lags, deltas, trailing means |
| Monetary growth | 4 | Log growth; the market-value pair carries a circularity warning |
| Age curve | 3 | Expanding-window peak estimate |
| Scale flag (`is_goalkeeper`) | 1 | Which of the two feature sets applies |
| **Total** | **79** | |

### 12.2 The four rules that shape it

**Rates, not totals.** Minutes travel as their own feature so a model can weigh
"good" against "played a lot" rather than being handed their product.

Availability exceeds 1.0 on 365 of 5,515 population rows, to a maximum of 1.14.
The cause was measured rather than assumed: those players made no more
appearances than their club played fixtures, so it is not extra competitions —
ASA counts elapsed minutes including stoppage time, so an ever-present player
accumulates slightly more than 90 a match. **The values are not clipped.** A
clip would turn "played every minute of a long season" into "played every
minute", which is the distinction the feature exists to make.

**A season-T aggregate needs no as-of join.** A finished season has a finished
box score and no part of it arrives later. This is safe *because* the prediction
date is 1 February of T+1 and would be unsafe under a mid-season convention; the
leakage audit says so on every one of these columns rather than once.

**Team-relative features are null for a multi-club season, never approximated.**
ASA pools those seasons and publishes no per-club minutes split, so "his share of
his team's expected goals" has no referent. Phase 3 recorded the decision in
`exclude_from_team_adjusted`; Phase 4 enforces it, and a test checks the artifact.

**Goalkeepers are a separate feature set.** Outfield columns are null for
keepers and goalkeeper columns null for everyone else, enforced on the table
itself, so nothing can rank a keeper against a striker on a scale neither of
them shares.

### 12.3 Where a leak would have been easiest, and what stops it

A lag is a `shift`, and a `shift` in the wrong direction is a time machine that
produces a column of entirely plausible numbers. Every trajectory column goes
through one function, `trajectory.lag_within_player`, which refuses a negative
period and refuses an unsorted frame. Two tests check the direction on the built
artifact rather than on a fixture: one reconstructs the lag independently, and
one asserts that no lagged column systematically equals the *following* season.

The age curve is the subtler case. Brief §13 asks for age curves, and fitting a
peak on the finished panel would hand a 2016 row a summary of its own future.
`position_peak_age_estimated` is an expanding-window quantity: at feature season
T it sees only seasons < T, is null until three have accumulated, and is
therefore **worse in 2018 than in 2024**. That is the honest state of the world
rather than a defect. Coverage: 78% of rows.

**A gap breaks a lag rather than spanning it.** A player seen in 2017 and again
in 2021 has no "previous season" worth the name;
`seasons_since_previous_observation` carries the gap so staleness is a feature
instead of a silent misdescription.

### 12.4 Collinearity, found here and handed to Phase 5

Brief §19 assigns the multicollinearity audit to Phase 5, against the assembled
matrix. Phase 4 runs a pre-scan anyway — every numeric outfield feature pair
above |r| = 0.95 — so Phase 5 inherits a list rather than a surprise. It is
recorded in `_model_frame_summary.json` and reproduced by each build.

One pair was found at r = 1.000 and **removed rather than reported**:
`available_minutes` was `team_games_scheduled × 90`, a deterministic restatement
of another feature. Shipping that deliberately would be worse than missing it.

Three pairs remain, all kept:

| Pair | r | Why it stays |
| --- | ---: | --- |
| `ga_interrupting_p90` ~ `ga_interrupting_p90_padj` | +0.997 | The possession adjustment is real but small against between-player variance: the proxy runs 0.39–0.61 (sd 0.038), so the multiplier spans 0.82–1.29 while the underlying rate varies far more. Brief §14 asks for a possession-adjusted metric; this is the honest measurement of how much it changes, and Phase 5 should not carry both into a linear model. |
| `minutes_played_trailing_3y_mean` ~ `minutes_share_of_available_trailing_3y_mean` | +0.984 | They differ only where fixture counts do — 2020, and expansion clubs — which is precisely the case the normalisation exists for. |
| `minutes_played_prev` ~ `minutes_share_of_available_prev` | +0.974 | As above. |

### 12.5 League strength: still none

Phase 3 established the adjustment is infeasible here — zero of 1,036 arrivals
and 651 departures have performance observed on both sides, and the obvious
fallback is selected on league standing by the club table's first-tier-only
coverage. **No coefficient is invented and no feature is adjusted for "league
quality."** Recorded in `config/config.yaml` as
`features.league_strength_adjustment: none` and asserted by a test, so its
absence is a decision rather than a gap someone later fills with a guess.

---

## 13. Targets

`src/features/targets.py`. Both tracks, built last and in a module of their own
so that no feature can be computed from a frame with a target in it.

### 13.1 Coverage, reported against the horizon rather than the panel

A null before the horizon arrives means "not yet"; a null after it means "did not
happen". Pooling them would make Track 1 look half-covered when its real gap is
players who left the league. Coverage below is over rows whose horizon **has**
arrived, in the modelling population.

| Target | Coverage | Positive rate |
| --- | ---: | ---: |
| `target_log_comp_t2` | 66.2% of 4,302 | — |
| `target_comp_doubled_t2` | 66.2% | 21.0% |
| `target_log_comp_t3` | 52.7% of 3,700 | — |
| `target_comp_doubled_t3` | 52.7% | 35.6% |
| `target_log_mv_t2` | 49.1% of 4,302 | — |
| `target_mv_doubled_t2` | 49.0% | 19.6% |
| `target_log_mv_t3` | 43.0% of 3,700 | — |
| `target_mv_doubled_t3` | 42.8% | 23.5% |
| `target_any_fee_transfer_t2` | 63.5% | 15.6% |
| `target_significant_transfer_t2` | 63.5% | 7.1% |

**Track 1's target coverage is 66%, not "near-complete".** §11 describes Track 1
as having near-complete coverage, and that is true of the *feature* side —
98.7% of panel rows carry a compensation observation. The target side is
different: a compensation figure for season T+2 exists only if the player is
still in MLS in T+2, and a third of them are not. That missingness is exit from
the league, which is an outcome the survivorship analysis already measures, not
a data gap. It is stated here because "near-complete coverage" was the phrase
that recommended Track 1 at the Phase 1 gate, and it does not describe the
labels.

### 13.2 Rules

- **Nulls are never imputed.** Target missingness is itself an outcome (brief
  §12, §46) and filling it would silently condition the model on survival.
- **Doubling is measured against the prediction-date value**, which is the
  feature the model is given — not against the season-T value, which would make
  the target partly a function of a staleness the model cannot see.
- **Transfer targets count only events wholly inside the window.** An event
  whose plausible interval straddles either edge is excluded and counted in
  `transfer_target_ambiguous_t{k}`, using the same interval machinery as the
  feature side. A transfer that may or may not have happened by T+2 cannot be a
  label for T+2.
- **A zero fee is censored, not free.** Transfermarkt records an undisclosed fee
  as 0, so "any fee-bearing sale" and "a sale above a threshold" are different
  questions and are kept apart. Fee magnitude is carried separately and is
  meaningful only conditional on a sale — brief §18's hurdle structure.
- **No transfer record means no transfer, not no observation.** A matched player
  with no rows in the transfers table did not move, and his label is `False`.
  The first Phase 4 build made it null, which defined the target only over
  players who transferred at some point — conditioning the label on the outcome.
  It dropped 1,012 of 2,732 matched rows (37%), concentrated on exactly the
  group least likely to be sold abroad, and inflated every positive rate: the
  any-fee rate read 24.7% and is 15.6%; the €1m rate read 11.2% and is 7.1%.
  Caught in the gate review, corrected, and pinned by three tests. The residual
  risk is the mirror image and is smaller: if the redistribution omits a move
  that happened, that row becomes a false negative — a measurement error rather
  than a selection effect.

---

## 14. The transfer-threshold power check

`python -m src.features.target_power` → `reports/transfer_target_power.md`.

DISCOVERY §9.2 raised this before any model existed and left it open at the
Phase 1 gate. It is settled here, and settled **before** the threshold was
chosen — running it afterwards would have made it a justification rather than a
test.

**How power is measured.** The classifier's job is ranking a shortlist, so the
question is how precisely AUC could be estimated in each rolling-origin test
fold at a reference value of 0.70. Hanley–McNeil's variance gives that from the
class counts alone, before any model exists. A fold passes when the 95% interval
half-width is ≤ 0.10, keeping the interval clear of 0.5. The classical
ten-events-per-predictor rule bounds the training side.

The observed **median in-window fee is €790k**, over the 1,720 prediction points
whose T+2 target is defined — not over the players' whole transfer histories,
which would justify a threshold against a different market.

| Threshold | Positives | Folds passing | Worst fold | Predictors supported | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| any fee > 0 | 425 | 5/5 | 39 positives | 5 | **PASS** |
| €500k | 264 | 3/5 | 24 | 2 | MARGINAL |
| €1m | 193 | 2/5 | 18 | 2 | MARGINAL |
| €2m | 132 | 1/5 | 8 | 1 | MARGINAL |
| €5m | 70 | 0/5 | 4 | 0 | **FAIL** |

**Decisions taken from this table.**

1. **€5m is confirmed infeasible and will not be modelled.** Zero folds support
   it and the smallest training fold supports zero predictors. This is the
   failure DISCOVERY §9.2 pre-registered a willingness to report.
2. **`target_any_fee_transfer_t2` becomes the primary transfer target** — the
   only variant every fold supports. DISCOVERY's option 2.
3. **€1m is retained as a secondary**, with its MARGINAL verdict recorded in
   `config/config.yaml` beside the threshold itself. It is reported with that
   verdict attached and never as a headline.

**The denominator is every matched player**, and only unmatched players are
excluded — an unmatched player cannot be observed moving, so counting him as a
negative would dilute the base rate with rows the label never described. It is
worth being precise about which exclusion is legitimate, because the first build
made the wrong one: a matched player with *no transfer history* is a negative,
not an absence, and skipping him computed every base rate over players who had
transferred at some point.

Correcting it left the positive counts unchanged — the recovered rows are all
negatives — and every verdict in the table above survives, with slightly more
precision. That the conclusions are stable under a 59% increase in the
denominator is worth more than the conclusions on their own.

Match coverage still rises from 30% (2015) to 87% (2023), so the early folds are
thin for a coverage reason rather than a modelling one, and the report tabulates
it.

---

## 15. Phase 5 gate conditions, pre-registered

Recorded before any model exists, because a criterion written after seeing the
results is not a criterion. All four are binding at the Phase 5 gate.

### 15.1 Track 1 must BEAT the naive previous-salary baseline

Not report alongside it. DISCOVERY §8.2 flagged the hazard: compensation is
mechanically related to its own past through contracts, raises and options, so a
model that predicts next year's salary from this year's will look strong while
containing no information about players. §10's contamination diagnostic then
*relocated* rather than dissolved the problem — salary's incremental R² over
performance is **0.350 on the compensation target against 0.087 on market
value**, the opposite of the direction the naive contamination story predicts,
and that 0.350 is mostly mechanical persistence.

| Requirement | Reference point |
| --- | --- |
| Track 1 model beats `guaranteed_compensation_prev` on held-out folds | The baseline is fitted and reported, never asserted |
| Reported as incremental R² over the baseline, **per fold**, not pooled | Fold-level variance is the point with 8–9 cohorts |
| **0.087** is the stated reference for what salary adds on Track 2 | If a Track 1 model's entire margin over the baseline is smaller than the mechanical component, say so |

If the Track 1 model does not beat the baseline, that is the result and it will
be reported as one. The compensation track exists because it is the
better-powered of the two, not because it is expected to flatter the project.

### 15.2 The Track 2 coverage confound must be addressed before any fold trend is claimed

**This is a blocker, not a caveat.** Track 2's label coverage runs 23.3% (2015)
→ 67.3% (2023) — it nearly triples across exactly the folds validation uses. A
fold-level performance trend and a fold-level coverage trend are therefore
confounded, and "the model improves in later folds" is indistinguishable from
"later folds are easier because more of the population is labelled" without
doing the work.

Four requirements, in order:

1. **Per-fold label coverage is reported adjacent to every per-fold metric** — in
   the same row of the same table, never in a separate one a reader has to
   cross-reference.
2. **Test whether performance tracks coverage.** Re-evaluate later folds
   restricted to a coverage level comparable to the earlier ones, and report
   whether the trend survives.
3. **Check the composition of the labelled set, not only its size.** §10.3
   established that match status is informative — a 14.6pp gap between players
   who stay in MLS and players who exit. Rising coverage may therefore be adding
   a *systematically different* population rather than more of the same, which is
   a different problem with a different remedy. Compare the labelled sets across
   folds on observable covariates, not just on n.
4. **If the confound cannot be separated, say so** and report Track 2 fold
   results without a trend claim.

**Track 1 is unaffected and is the control.** Its label coverage is roughly flat
across the panel (65.9% → 63.8%), so a trend there is not a coverage artefact.
That contrast is the cleanest available evidence about which trends are real.

### 15.3 Position-specific models: pooled by default, separate only where n supports it

Brief §23 asks for the comparison to be made **empirically** and explicitly warns
against assuming position-specific models are better. It does not ask for eight
models regardless of sample size, and the data does not support eight.

In-population counts:

| Position | Rows | Separate model tested? |
| --- | ---: | --- |
| FB | 1,039 | to be decided empirically |
| CB | 1,037 | to be decided empirically |
| W | 932 | to be decided empirically |
| ST | 700 | to be decided empirically |
| DM | 595 | to be decided empirically |
| CM | 536 | to be decided empirically |
| GK | 420 | **always separate** — see below |
| AM | **256** | expected not to support one |

- **Default: a pooled model with position interactions.**
- Separate models are fitted and compared **only where n supports it**, with the
  threshold stated in advance rather than chosen from the results.
- **The comparison is reported either way** — including for positions where a
  separate model was tried and lost.
- **Which positions were tested separately and which were not is documented with
  the counts**, so a reader can see what was not attempted rather than only what
  succeeded.

**Goalkeepers stay separate on the §13 rationale, not on sample size.** ASA
publishes distinct goalkeeper endpoints and a keeper has no meaningful
`xgoals_p90`; the two feature sets are disjoint by construction. GK would remain
a separate model at any n, and if its 420 rows prove too few the honest response
is to report that the goalkeeper model is underpowered — not to pool keepers with
outfielders on a scale neither shares.

### 15.4 Uncertainty intervals must be calibrated, and the calibration reported

The gate question is *"does it beat the naive baseline out-of-sample, and are the
intervals calibrated?"* — two questions. Empirical coverage of every published
prediction interval is measured on held-out folds and reported against its
nominal level. An interval that is not calibrated is labelled as such rather
than published at its nominal width.

---

## 16. Phase 5 results — modelling and temporal validation

`python -m src.models.train` · `python -m src.models.diagnostics` ·
`python -m src.models.report` → `reports/model_performance.md`.

Every figure is out-of-sample under expanding-window rolling-origin validation:
train on seasons up to S, test on S+1. Hyperparameters are chosen inside each
training fold on a held-out training season, never against the test fold. Five
scored folds, 2019–2023.

### 16.1 The gate condition, answered

§15.1 required Track 1 to **beat** the naive baseline. The bar is a univariate
regression of the target on the compensation known at the prediction date,
fitted per fold.

| Model | R² mean | Range | vs bar | Beats bar |
| --- | ---: | --- | ---: | --- |
| LightGBM | **0.715** | 0.686–0.755 | **+0.107** | **5/5 ✅** |
| `salary_at_prediction_date_fitted` (the bar) | 0.608 | 0.566–0.683 | — | — |
| Elastic net | 0.588 | 0.531–0.651 | −0.019 | 2/5 ❌ |
| Ridge | 0.579 | 0.478–0.664 | −0.029 | 2/5 ❌ |

**Only the gradient-boosted model clears the bar. Both linear models fail it**,
and they fail it narrowly enough that "roughly as good as one variable" is the
accurate description of an 85-feature ridge here. That is exactly what DISCOVERY
§8.2 predicted: compensation is mechanically related to its own past, and a
linear model cannot add to that relationship.

**The margin against the 0.087 reference.** §15.1 named 0.087 — what salary adds
over performance on the market-value target — as the reference point. LightGBM's
entire margin over the naive baseline is **+0.107**, the same order of magnitude.
The honest reading: the model adds real information beyond the player's current
price, and the amount it adds is comparable to the quantity §10 identified as
largely mechanical. It is not a large margin, and it should not be described as
one.

**A first version of the baseline scored −0.40** by carrying the earlier log
salary forward unchanged. That is a straw man — MLS compensation inflates, so a
carried value is systematically low two seasons on — and beating it would have
proved nothing. It is retained in the results table as
`salary_at_prediction_date_carried` so the difference between the weak and
strong forms of "the naive baseline" is visible rather than assumed.

### 16.2 The other two targets

| Target | Bar | Best | Margin | Folds |
| --- | ---: | ---: | ---: | --- |
| Track 2 — market value T+2 (R²) | 0.361 | **0.638** | +0.277 | 5/5 ✅ |
| Any fee-bearing sale T+2 (AUC) | 0.702 | **0.775** | +0.074 | 5/5 ✅ |

Track 2's bar is much weaker than Track 1's — 0.361 against 0.608 — because a
Transfermarkt valuation is less persistent than a salary. Two seasons on, what a
player is *worth* has moved considerably more than what he is *paid*, which is
the asymmetry the dual-track design was built to exploit.

Worth stating plainly: `age_and_performance`, a small ridge with **no monetary
feature at all**, scores 0.364 on Track 2 — matching the current-valuation
baseline. Performance and age alone predict future market value about as well as
today's price does.

### 16.3 Are the intervals calibrated?

Split conformal, calibrated on a held-out training season per fold. The
guarantee holds under exchangeability and a temporal panel is not exchangeable,
so the empirical coverage is the result and the nominal level is only the claim
being tested.

| Track | Nominal | Empirical | Folds on target | Median width | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Track 1 | 80% | 79.6% | 5/5 | ×3.2 | **calibrated** |
| Track 1 | 90% | 90.0% | 5/5 | ×4.5 | **calibrated** |
| Track 2 | 80% | 76.8% | 4/5 | ×4.6 | **calibrated** |
| Track 2 | 90% | 88.2% | 4/5 | ×8.6 | **calibrated** |

Width is a multiplicative factor, because the target is logged. **A ×4.5
interval is calibrated and enormous**: a 90% interval on a $500k player runs
from roughly $240k to $1.1m. The interval is honest; it is not precise, and a
scouting report that quotes it should say both.

**The classifier is the exception.** It ranks well and its raw scores are not
probabilities — Brier skill +0.042 over the base rate, and calibration gaps up
to 26 percentage points. Isotonic recalibration on a held-out training season
lifts pooled skill to +0.094 and cuts the maximum gap to 0.158, and because
isotonic is monotone the ranking and the AUC are unchanged by construction. It
improves four folds and worsens 2019, the earliest and smallest. **The
probabilities should be used as an ordering, not as probabilities**, and the
model card says so.

### 16.4 What the model is actually using (brief §33)

Ablation removes a feature group and re-scores. *Loss* is what the removal costs.

| Group removed | Track 1 loss | Track 2 loss | Classifier loss |
| --- | ---: | ---: | ---: |
| `monetary` | **0.266** | 0.085 | 0.009 |
| `age` | 0.013 | **0.113** | 0.022 |
| `transfermarkt_presence` | — | 0.023 | **0.047** |
| everything else | ≤0.006 | ≤0.016 | ≤0.007 |

The `monetary` block **alone** scores 0.670 on Track 1 against a full model of
0.715 — 94% of the model from one family of features, and 10% more than the
single-variable bar. Everything else in the matrix is worth about 0.045 of R²
between them.

**The three targets are three different problems.** Track 1 is compensation
predicting compensation and almost nothing else matters. Track 2 is led by
**age**, ahead of money — which is the most encouraging result in the phase,
because age is not a price and a model leaning on it is not simply reading the
market back to itself. The transfer classifier is led by Transfermarkt presence
and prior transfer history, which is partly a statement about who gets tracked
rather than who gets sold, and is flagged as such.

### 16.5 Position-specific models (brief §23)

Threshold fixed in advance at 400 rows. Pooled means one model with position as
a feature; separate means one model per position.

| Target | Positions tested separately | Separate wins | Positions not tested |
| --- | --- | --- | --- |
| Track 1 | CB (528), FB (528), W (479) | 0/5, 0/5, 0/5 | DM 334, ST 330, CM 266, AM 123 |
| Track 2 | CB (409) | 0/5 | W 392, FB 346, ST 234, DM 219, CM 205, AM 125 |
| Classifier | CB (552), W (474), FB (435) | 1/5, 0/5, 2/4 | ST 347, DM 285, CM 265, AM 160 |

**The pooled model wins on every target and every position on average**, by
0.03–0.13, and separate models take a minority of individual folds only on the
classifier's centre-back and full-back slices. Brief §23 asks
for the comparison to be made empirically and warns against assuming
position-specific models are better; it was, and they are not. Sharing strength
across positions beats fitting each one alone at these sample sizes, and
attacking midfield — 123 to 160 rows depending on target — could not have
supported a separate model on any reading.

**Goalkeepers remain separate on the §13 rationale, not on sample size.** ASA
publishes distinct goalkeeper endpoints and the two feature sets are disjoint by
construction, so pooling a keeper would score him on a scale he does not share.
That holds at any n, and if the goalkeeper model proves underpowered the honest
response is to report that rather than to pool.

### 16.6 Multicollinearity (brief §19)

18 feature pairs correlate at or above 0.90 and 11–12 features carry a variance
inflation factor at or above 10, after the exact duplicates described in §16.7
were removed. Before that removal the worst was **1.5 × 10¹⁵** — a singular
correlation matrix, which is what two identical columns produce. The worst
remaining is 118, on `minutes_played`.

The concrete consequence, measured: dropping `age_squared` moves the
coefficient on `age_at_prediction_date` from +0.586 to −0.010, **a sign flip**.
Whatever that coefficient was, it was not age's effect. This does not bias
predictions and it is not leakage. It destroys the **interpretation** — a
coefficient with a VIF of 40 is not that feature's effect, and brief §28's
explainability work has to account for that rather than print a coefficient
table. Phase 4's collinearity pre-scan meant this arrived as a list rather than
a surprise.

### 16.7 Two faults the modelling found in the feature layer

Building a model on the panel is itself a test of the panel, and it failed twice.

**`salary_season` was in the design matrix.** It correlates with `season` at
1.000, and `season` had been excluded on the stated grounds that a model given a
season number will extrapolate a time trend it cannot validate. Excluding one
and leaving the other was that rule with a hole in it, and under rolling-origin
validation the hole is not harmless: every test row lies beyond the range any
split on it was learned on. `salary_season_lag` and
`salary_is_for_feature_season` carry the same information *relative to T*, which
is what a model should see.

**Pairs of exactly identical columns reached the design matrix** —
`age_at_prediction_date` ~ `age_at_league_year_end` and `n_teams` ~
`multi_club_season`. Phase 4's collinearity pre-scan missed them because it
compared only the columns *it created* and never compared those with the ones
carried forward from the panel. The scan is now widened at both ends, and the
design drops exact duplicates with the partner named in the reason.

The panel may legitimately carry both age conventions — the U22 rule needs the
League Year one specifically — so the rule is not "never two identical columns"
but **"never two identical columns in a model"**.

**Removing all of them changed the results very little**, which is the point of
checking rather than assuming: LightGBM moved 0.7135 → 0.7145 on Track 1,
0.6410 → 0.6382 on Track 2, and 0.7724 → 0.7754 on the classifier. The linear
models lost ground (ridge 0.601 → 0.579), which is what should happen when a
penalty stops being able to split weight across two copies of age.

### 16.8 A dependence that is reported, not removed

A player appears in several seasons, so the same player can be in a training
fold and a test fold in different years. That is temporally legitimate — it is
predicting his future from his past — but it makes fold errors correlated within
a player, so a fold's standard error is optimistic. **68–72% of the average test
fold is a player the training folds have already seen** — 72% on Track 1
(69–76% across individual folds), 68% on Track 2, 69% on the classifier. That is
a large share, it is reported per fold in `model_results.json`, and it means the
fold-to-fold spread understates real uncertainty rather than bounding it. The
alternative, dropping repeat players, would discard the repeated-measures
structure that makes the panel a panel.

---

## 17. Phase 6 gate conditions, pre-registered

Recorded **before any Phase 6 code exists**, for the same reason §15 was: a
criterion written after seeing the result is not a criterion, it is a
description. All five are binding at the Phase 6 gate.

The Phase 5 gate response required one of these explicitly — *"pre-register the
consequence before running it… so the verdict can't be negotiated after seeing
the result"* — and named §15 as the place. §15 is the Phase 5 block and is left
exactly as it was written, so the Phase 6 conditions are recorded here instead,
and §17.2 is the condition that response asked for.

### 17.1 The undervaluation signal must add information beyond the price level

The Phase 6 gate question is *"does the signal add information beyond 'pick
cheap players'?"*, so the test is **nested**, not standalone. A residual that
merely reproduces the price ranking has added nothing, and a residual scored on
its own would not reveal that.

**The signal.** An undervaluation residual is

    residual = observed log price at the prediction date
             − price implied by performance and characteristics

where the implied price comes from a model fitted **on the training folds only**
and using **no monetary feature and no Transfermarkt-presence feature** — the
quantity is meant to be what a player's performance says he should cost, and a
field recording whether Transfermarkt tracks him is neither performance nor
characteristic. A *negative* residual is the undervaluation direction: paid or
valued less than the performance implies.

Two are built, one per price: `comp_residual` from guaranteed compensation and
`mv_residual` from market value.

**Why nested, precisely.** The residual is `price − f(performance)`. A model that
already contains the price and then receives the residual is algebraically a
model that has received `f(performance)`. So the increment is exactly the
question the gate asks — *does what performance implies about the price add
anything to the price itself* — and it also disposes of a confound that would
otherwise sink the test: market-value growth is `MV(T+2) − MV(T)`, the residual
contains `MV(T)`, and any noise in `MV(T)` produces mechanical mean reversion
between them. That mechanism runs entirely through the price level, which the
nested baseline already holds.

**The outcomes**, each evaluated over the same rolling-origin folds Phase 5 used:

| Outcome | Metric |
| --- | --- |
| Market-value growth to T+2 | R² |
| Any fee-bearing sale by T+2 | AUC |
| Breakout — market value doubled by T+2 | AUC |
| Compensation growth to T+2 | R² |
| Transfer fee given a sale | R², on the sold rows only |

**The verdict, per signal × outcome**, fixed here:

| Verdict | Condition |
| --- | --- |
| **PASS** | mean increment over the price-only model > 0 **and** positive in ≥ 4 of 5 folds |
| **WEAK** | mean increment > 0, positive in fewer than 4 folds — reported as unstable, not as a signal |
| **FAIL** | mean increment ≤ 0 |

A PASS whose mean increment is below **0.01** of R²/AUC is additionally labelled
**immaterial** and may not be described as a finding. Materiality and
direction are different things and this project reports both.

### 17.2 If the Track 1 residual carries no out-of-sample signal, Track 1 is a control, not a product

This is the condition the Phase 5 gate response required, with its consequence
fixed in advance.

Phase 5 established that Track 1's R² of 0.715 is 94% one feature family on a
mechanically persistent target, that its honest headline is the **+0.107 margin**
over the naive baseline rather than the level, and that the residual — what is
left after the price is removed — is a much smaller quantity than the R²
suggests. Three pieces of converging evidence say the residual may carry
nothing: salary's incremental R² over performance is only **0.087** on the
market-value target, the compensation target is mechanically sticky, and 83
linear features lost to one variable.

**Two Track 1 signals are tested**, because "the Track 1 residual" has two fair
readings and both are checked rather than the more convenient one:

1. `comp_residual` — observed compensation minus performance-implied
   compensation, as defined in §17.1.
2. `comp_model_margin` — Track 1's own predicted log compensation at T+2 minus
   the naive fitted baseline's prediction for the same row. This is literally
   what the model adds over the price, per player.

**The consequence.** If **neither** signal reaches PASS on **any** forward
outcome in §17.1, then:

- Track 1 is described as a **control** in `README.md`, `MODEL_CARD.md`,
  `EXECUTIVE_SUMMARY.md` and this document — in the same non-softening language
  the Track 2 framing gets, and in the same place the R² appears;
- no Opportunity Score component may be derived from Track 1;
- the Phase 6 review states it as a headline finding, not a caveat.

If either reaches PASS, the increment is reported with its fold spread and the
control framing is not used. There is no third outcome and no re-specification
after the fact: the signals, the outcomes and the thresholds are the ones
written above.

### 17.3 The Opportunity Score is an ordering, not an expectation

Brief §30 offers `P(breakout) × projected_future_value − estimated_acquisition_cost`
and explicitly says not to adopt it automatically. Phase 5 makes the reason
concrete rather than stylistic: the classifier's AUC of 0.775 is a usable
ordering, and its Brier skill of **+0.041** raw (**+0.084** after isotonic
recalibration, with a calibration gap still at 0.159) means the numbers attached
to that ordering are not probabilities. Multiplying an uncalibrated probability
by a projected value produces a figure in dollars that no dollar backs.

So, binding:

- **The score is built on within-season ranks**, and the classifier enters it
  only as a rank. No published component multiplies a probability by a value.
- **The score is not denominated in currency** and is not called expected
  surplus. Where a currency figure appears anywhere in Phase 6 it is labelled
  **simulated value creation**, per brief §29.
- **Every component carries a provenance label** — observed / estimated /
  predicted / simulated / assumed — wherever the score is displayed, per §30.
- **Alternative formulations are fitted and compared**, not asserted, including
  the brief's own formula, so the reason for rejecting it is a measurement.
- **No recommendation is published without its interval.** Phase 5's 90%
  interval spans a factor of 4.6 — $235k to $1.1m on a $500k player — which is
  calibrated and nearly unusable for a recruitment decision. That is a finding
  and is reported as one wherever the score is shown, not a footnote.

### 17.4 No era comparison without composition matching

Phase 5 §4.5 found that Transfermarkt's labelled population changed *character*,
not merely size: the compensation SMD between labelled and unlabelled players
runs **+0.379 in 2015 to −0.055 in 2023** — it flips sign — while the age and
minutes gaps widen. Coverage-matched thinning fixes a size difference and cannot
fix this.

So any Phase 6 statement of the form "this would have worked in 2017" is either
run on a composition-matched population or is not made. A backtest season's
label coverage and the labelled share **of each selected portfolio** are
reported in the same table as its outcomes, because a strategy that happens to
select well-tracked players is measured on a different population from one that
does not, and the difference would otherwise read as skill.

### 17.5 Ranking stability is reported, and an unstable ranking is described as unstable

Brief §48: *"A model that produces completely different rankings under minor
specification changes should not be presented as highly reliable."*

Top-N overlap is measured across the specification changes §34 asks for —
alternative score weights, alternative breakout thresholds, alternative N,
alternative random seeds, and the residual-only and growth-only scores. The
threshold is fixed here: **mean top-20 overlap below 0.50** means the ranking is
described as specification-sensitive wherever it is published, and the
individual names are not presented as recommendations. Between 0.50 and 0.75 it
is reported with the overlap figure attached.

Stability is also reported *across* seasons, positions, age bands, compensation
tiers and market-value tiers (§48), as subgroup metrics rather than a single
pooled number.

---

## 18. Phase 6 results — business evaluation, signal, Opportunity Score

`python -m src.evaluation.oos` · `undervaluation` · `opportunity` · `backtest` ·
`robustness` · `report` → `reports/business_evaluation.md`.

Every figure is out-of-sample. Models are fitted on seasons strictly before the
row's own and predict on the **whole eligible population** of the test season
rather than on the labelled subset, because a club at the prediction date cannot
filter on an outcome two years away and §10.3 established that whether an outcome
later gets recorded is correlated with the outcome itself. 2,442 rows across five
scored folds, 2019–2023, from a panel of 3,249 — the extra 807 rows are 2017–2018
and carry signals for the nested comparison to fit on. They are never scored.

### 18.1 The gate question, answered

*Does the signal add information beyond "pick cheap players"?*

**Yes, and less than the headline suggests.** Three separate measurements, and
they do not all point the same way:

| Measurement | Result |
| --- | --- |
| Nested increment over price (§17.1) | Real: the largest is **+0.220 R²** on market-value growth, from Track 2's predicted growth |
| Portfolio backtest against `cheapest` (§29) | **+0.917 vs +0.876** median log growth — an edge inside the bootstrap interval |
| Once age is in the baseline | The residual's increment falls from **+0.031 to +0.011** |

The nested test says the signal exists. The backtest says that at a
twenty-player shortlist it is not distinguishable from picking cheap players.
Both are reported because both are true, and the second is the one a sporting
director is exposed to.

### 18.2 The compensation residual points the wrong way

This is the phase's most important single result and it is a negative one.

`comp_residual` clears §17.1 on market-value growth (**+0.031**, 5/5 folds,
material) and on breakout (**+0.014**, 5/5, material). Its fitted coefficient is
**positive in 5 of 5 folds on every outcome it passes** — meaning players paid
*more* than their performance implies are the ones who subsequently appreciate,
get sold, and break out. That is the reverse of the undervaluation story the
residual was built to express.

An increment in R² is direction-agnostic, so a table showing only the increment
would report this as a success. The direction column exists so it cannot.

**The mechanism, diagnosed post-hoc and labelled as post-hoc.** MLS pays veterans
more, so a young player's performance-implied compensation is low, his residual
is therefore high, and young players appreciate. Adding age to the baseline tests
it directly:

| | Increment | Folds + | Direction correct |
| --- | ---: | :---: | :---: |
| Against price alone (pre-registered) | +0.0307 | 5/5 | **0/5** |
| Against price **and age** (diagnostic) | +0.0105 | 4/5 | **5/5** |

So roughly two-thirds of the apparent signal was age, and a real, much smaller
undervaluation signal survives underneath it — pointing the right way once age is
held. The §17.1 verdicts remain the ones computed against the pre-registered
baseline. A criterion is not re-specified because a result was surprising, and
the age control is reported as what it is: a diagnostic added after seeing the
answer, which happens to improve the story and is therefore labelled twice.

### 18.3 The market-value residual carries nothing

`mv_residual` fails or is immaterial on every outcome under both baselines. The
compensation residual works and the market-value one does not, and §10.2 predicts
exactly that: a Transfermarkt valuation is *already* partly a model of age and
performance, so the residual has been used up by the valuer before this project
sees it. A salary is set by a bargaining process carrying different information —
reputation, negotiation, roster mechanisms, contract timing — and it is that
difference the compensation residual is reading.

This is the clearest evidence in the project for the brief §32 question. Salary
does contain information about future value beyond observable on-field
performance. A third-party valuation, for this purpose, does not.

### 18.4 §17.2 — Track 1 is a product, not a control

Both pre-registered Track 1 signals reach PASS:

| Signal | Best outcome | Increment | Folds + | Direction |
| --- | --- | ---: | :---: | :---: |
| `comp_residual` | market-value growth | +0.031 | 5/5 | 0/5 — inverted |
| `comp_model_margin` | compensation growth | **+0.077** | 5/5 | **5/5** |

`comp_model_margin` — Track 1's prediction minus the naive fitted baseline's, per
player — is the cleaner of the two: it adds +0.077 R² on compensation growth and
+0.021 on market-value growth, with the coefficient in the theorised direction in
every fold under both baselines. The control framing of §17.2 is therefore **not**
used.

That verdict is narrower than it sounds. Track 1's R² of 0.715 remains 94% one
feature family, its honest headline remains the **+0.107** margin, and what §17.2
establishes is only that the residual is not empty. It is not a licence to
describe the level as a result.

### 18.5 The backtest (brief §29)

Twenty slots per season from the players a club could see, outcomes counted two
years later. Selected rows, full table in `reports/business_evaluation.md`:

| Strategy | Median log MV growth | Breakout | Fell | **Scoreable** | Mean age |
| --- | ---: | ---: | ---: | ---: | ---: |
| Model predicted growth | **+0.917** | 0.656 | 0.10 | 0.99 | 21.4 |
| `cheapest` — the gate's opponent | +0.876 | 0.571 | 0.18 | **0.63** | 22.7 |
| Opportunity Score | +0.805 | 0.610 | 0.10 | 1.00 | 23.7 |
| `youngest` | +0.531 | 0.466 | 0.29 | 0.93 | 19.2 |
| `random` | −0.098 | 0.195 | 0.52 | 0.59 | 27.2 |
| `highest_performance` | −0.166 | 0.202 | 0.54 | 0.69 | 27.7 |
| `highest_current_market_value` | −0.533 | 0.063 | 0.76 | 0.95 | 25.6 |

**Four things in that table matter more than the ordering.**

**The scoreable column is not decoration.** `cheapest` has a market-value outcome
for 63% of its picks against the model's 99%. The two are not measured on the
same population, so the 0.041 gap between them is partly a difference in who can
be measured. §17.4 puts that column in this table for exactly this reason.

**The bootstrap intervals overlap heavily.** Model +0.956 [+0.704, +1.229];
`cheapest` +0.820 [+0.520, +1.114]. At twenty players and five seasons the model's
edge over picking cheap players is not distinguishable from noise, and no claim
is made that it is.

**Ranking on current performance destroys value.** All three performance-ranked
baselines are negative, and ranking on current market value is −0.533 with 76% of
the portfolio falling. The best current performers are older and already priced;
this is the arbitrage claim stated as its contrapositive.

**No return on investment is claimed anywhere.** Acquisition costs for incoming
players are not observable in this data, so the budget is a *compensation* budget
and every currency figure is labelled **simulated value creation**, per brief §29.

### 18.6 The Opportunity Score (brief §30)

**An ordering, not an expectation**, per §17.3. Brief §30's product form —
`P(breakout) × projected_value − cost` — is built and backtested rather than
dismissed, and it finishes at +0.271 against the rank composite's +0.805. Its
two defects are the ones §17.3 named in advance: the probability is not
calibrated, and `cost` has to stand in for an acquisition fee this data does not
observe.

Five components, each labelled observed / estimated / predicted / simulated /
assumed, with the manifest generated from the same definitions the score uses so
a component cannot be added without appearing in its own labelling.

**Three findings about the score that are not flattering and are reported
anyway.**

1. **It loses to its own best component.** `growth_only` scores +0.917 against
   the weighted composite's +0.805. The weighting costs 0.11 of log growth.
2. **Its largest component correlates 0.64 with picking cheap players.**
   `value_growth_rank` against `acquisition_cost_rank`, Spearman 0.636. A
   composite whose components agree that strongly is one component with a
   committee.
3. **It is computable for 59–80% of the population, and the players it cannot
   score are systematically cheaper** — mean compensation $678k scoreable
   against $420k unscoreable in 2019. Three of five weighted components need a
   market value, and §4.5 established the tracked subpopulation changed
   character across exactly these seasons.

### 18.6a What the ASA-only tier is worth

Phase 1 gate condition 2 requires the pipeline to produce a complete deliverable
with the Transfermarkt overlay disabled. Every phase has verified that it runs.
Phase 6 is the first that can say what the result is *worth*, and the answer is
sobering.

Two reduced formulations are scored, named for what they actually need:

| Formulation | Needs | Median log MV growth | Breakout | Overlap with default |
| --- | --- | ---: | ---: | ---: |
| Full Opportunity Score | valuations | **+0.805** | 0.610 | — |
| `no_valuation` | the overlay, no valuations | +0.599 | 0.480 | 0.27 |
| `asa_only` | nothing beyond ASA | **+0.104** | 0.316 | **0.10** |

**The ASA-only ordering is close to worthless as a recruitment signal**: +0.104
against `cheapest` at +0.876 and `random` at −0.098, and its top-20 overlaps the
full score's by 0.10 — the two shortlists are nearly disjoint. The tier runs, it
produces every artefact, and its recommendations are not ones this project would
stand behind. That is a more useful statement than "the ASA-only tier works",
and no earlier phase was in a position to make it.

**The naming defect this exposed.** Until the ASA-only tier was actually run
through Phase 6, there was one reduced formulation and it was called `asa_only`
on the grounds that it used no market-value column. It uses the sale classifier,
whose target is built from Transfermarkt *transfer* records — so it did not exist
on the tier it was named for, and nothing caught that because the primary tier
runs it happily. Components now declare both dependencies separately, the two
formulations are named for what each needs, and tests assert that a formulation
called ASA-only contains no component requiring the overlay.

**Re-weighting after seeing that table would be fitting the test set.** So the
weighting is instead selected *prospectively* — before each season, use whichever
formulation worked best on the seasons already finished:

| | Mean median log MV growth |
| --- | ---: |
| Chosen forward-only, 4 folds | +0.786 |
| The fixed default | +0.805 |
| Best in hindsight, achievable by nobody | +1.008 |

Choosing from history does not beat the fixed default. The formulations are not
distinguishable on five seasons of evidence, and the gap to hindsight is the size
of the number a reader would have been quoted if the winner had been picked off
the backtest table.

### 18.7 Stability (brief §48, §17.5)

**Verdict: QUALIFIED** — mean top-20 overlap 0.61, between the pre-registered
0.50 and 0.75, so the ranking is published with the overlap figure attached.

**And that mean averages two answers.** The ranking is 0.94 stable to input noise
and **0.41** stable to how its components are weighted; on the weighting dimension
alone it is specification-sensitive, and that is the dimension a reader choosing a
shortlist is exposed to. The pre-registered verdict stands as written and the
split is reported beside it, because letting a mean of two numbers stand in for
two numbers is what this project criticises elsewhere.

Across the population (§48) the score is positively associated with subsequent
growth in **every** subgroup tested — season, position, age band, compensation
tier, market-value tier — Spearman 0.33 to 0.65, negative nowhere. It is weakest
in the lowest compensation tier (0.334) and strongest for centre-backs (0.622)
and mid-tier valuations (0.618). Shortlist nesting is exact: every top-10 sits
inside its top-20 and every top-20 inside its top-40.

### 18.8 What Phase 6 found in its own work

- **Three brief §29 baselines selected zero players and reported zeros**, because
  the panel was not carrying their performance columns. Zero growth and no growth
  render identically in a table; a strategy that cannot run now says so.
- **The breakout-sensitivity table stated one quantity twice with different
  values** — a log1p-differenced reconstruction disagreed with the Phase 4 label
  on 49 of 1,434 rows, every one a player whose value doubled *exactly*.
- **The same table silently lost its Opportunity Score column**, because
  `backtest.STRATEGIES` is populated by a function this module did not call.
- **`Design.frame_view` was the caller's responsibility**, with a comment
  explaining that duplicating the row selection is how copies drift apart. A
  second consumer forgot and fitted the naive baseline on a column of NaN. The
  selection now lives in one function.
- **A score formulation was named for a tier it could not run in** (§18.6a),
  found by running that tier rather than by reasoning about it.

---

## 19. Phase 6b — post-hoc exploration, and what is recorded before it runs

**Everything in Phase 6b is post-hoc and is labelled post-hoc wherever it
appears.** §17 stands exactly as written. No result in this section replaces a
pre-registered one, and no Phase 6 verdict is recomputed, softened or restated
because of anything found here. Where a 6b result sits beside a Phase 6 result,
the Phase 6 result is the one that carries the gate.

The distinction matters more than usual here, because 6b is explicitly a search:
brief §31 lists several candidate signals and Phase 6 tested essentially one, so
this tries three more and two target specifications. A search that reports only
its successes is not a search, it is a selection — hence the binding conditions
in §19.4.

### 19.1 What is being tried, and why it is not a re-specification

**Part A — three further §31 signals.** Phase 6 tested residuals. These are
conceptually different quantities, not variants of the same one:

| Signal | What it measures | Why it is not a residual |
| --- | --- | --- |
| `trajectory_signal` | direction of change in production across consecutive seasons | The target is future appreciation; *improvement* is different information from *quality*, and a residual measures quality against a price |
| `age_curve_deviation` | production relative to a position-specific ageing curve (brief §14) | Phase 6 found two-thirds of the compensation residual's increment was age. That is a result to build on, not only a nuisance to control away |
| `playing_time_growth` | change in minutes and in share of available minutes | Role change is a club's revealed opinion, expressed before the market reprices |

**Part B — a growth target for Track 1.** `log1p(guaranteed_compensation)` at
T+2 is dominated by compensation at T. Contracts are sticky, so the model is
largely predicting a number it already holds; that is why R² = 0.715 sits beside
a modest margin over a one-variable baseline, and why 83 linear features lost to
that variable. A growth target *removes* the mechanical persistence rather than
asking the model to overcome it.

Four specifications, all evaluated:

1. `level` — the existing `target_log_comp_t2`, carried for comparison.
2. `growth` — `log1p(comp_{T+2}) − log1p(comp_T)`.
3. `growth_residual` — the residual from regressing T+2 compensation on T
   compensation, **fitted on the training window only** per brief §24. Not the
   same as (2): (2) fixes the slope at 1, this one fits it.
4. `cohort_growth` — growth minus the median growth of players at the same age
   and position, with **cohort medians computed on training seasons only**. This
   strips league-wide inflation (relevant given the 2023 spending shift) and the
   mechanical rises young players see regardless of merit, and it addresses the
   age finding at the level of the target rather than fighting it as a feature.

**Track 2's targets are not touched.** Market-value growth and any-fee transfer
are already change-based or event-based; the binding constraint there is coverage
and power, not target design.

### 19.2 The expectation, recorded before the run

**A growth target will very likely score a LOWER R² than 0.715, and that is the
inflated number going away rather than a regression in quality.**

This is written here, before any growth target has been fitted, precisely so a
lower R² cannot be read as failure after the fact — and equally so that a
*higher* one would be surprising enough to demand explanation. Three reasons to
expect the fall:

- a difference of two noisy quantities is noisier than either;
- the persistent component that makes the level target easy is exactly what the
  growth target subtracts;
- the naive previous-salary baseline, which reaches 0.608 on the level target,
  should collapse toward zero on growth **by construction** — so the comparison
  the level target's R² was flattering itself against disappears too.

**The quantity to compare across targets is therefore not R².** It is the margin
over that target's own naive baseline, and whether the ordering it produces is
useful in the backtest. A growth target scoring 0.15 against a baseline of 0.02
is a better model than a level target scoring 0.715 against a baseline of 0.608,
and this section is written now so that sentence cannot be accused of being
written afterwards.

### 19.3 Part C — the comparison is itself the finding

The level and growth targets are reported **side by side, in their own
subsection**, not as one number and a footnote. The comparison is what
demonstrates *why* the level target flattered the model, and that demonstration
is more informative than either number alone.

### 19.4 Binding conditions on the exploration

1. **Age is in the nested baseline from the start** — `price_and_age`, not price
   alone with age added afterwards when a sign disappoints. The price-only
   baseline is reported too, for continuity with §17.1, and is secondary here.
2. **Direction is reported with every increment.** Phase 6's sign inversion is
   exactly what an increment-only table hides, and three new signals are three
   new chances to repeat it.
3. **Every signal and every target is reported regardless of outcome.** If none
   clears, that is the finding and it strengthens the Phase 6 conclusion rather
   than weakening it.
4. **No hyperparameter search and no model-class expansion.** The Phase 5 grid —
   three alphas, two depths — is used unchanged. With three to five folds a
   larger space fits the validation scheme, and Phase 5 established that the
   binding constraint here is information rather than algorithm.
5. **Anything tried appears in the write-up.** A specification tried and not
   reported would make the exercise a selection, and would invalidate it.
6. **The §17.1 verdict thresholds are reused unchanged** — PASS needs a positive
   mean increment and positivity in at least 4 of 5 folds; below 0.01 is
   immaterial. Reusing them means 6b cannot clear a bar Phase 6 could not.

### 19.5 What a null result here would mean

If none of the three signals clears and the growth target does not improve the
margin, the conclusion is **not** that the exploration failed. It is that the
Phase 6 finding — the signal is weak, direction-ambiguous and substantially
age — survives a deliberate attempt to find something better, which is a
stronger statement than the Phase 6 result alone. That reading is recorded here,
before the result, so it is available whichever way the numbers fall.

---

## 20. Phase 6b results — post-hoc exploration

`python -m src.evaluation.growth_target` and the Phase 6 chain re-run with the
Part A signals in the panel → `reports/business_evaluation.md` §5.

**Everything in this section is post-hoc.** §17 stands as written, no Phase 6
verdict has been recomputed, and §17.2's resolver filters on `phase == "6"` so a
signal below cannot decide a pre-registered verdict in either direction.

### 20.1 Part A — two of three signals carry nothing

Against the primary age-controlled baseline, linear family, five outcomes each:

| Signal | Best outcome | Increment | Folds + | Direction | Verdict |
| --- | --- | ---: | :---: | :---: | --- |
| `age_curve_deviation` | market-value growth | **+0.0318** | 4/4 | 4/4 | PASS, material |
| `playing_time_growth` | compensation growth | +0.0074 | 3/5 | 5/5 | WEAK, immaterial |
| `trajectory_signal` | market-value growth | +0.0021 | 2/4 | 4/4 | WEAK, immaterial |

**Trajectory and playing-time growth carry nothing that survives inspection.**
Every increment is below the 0.01 materiality line, most are WEAK rather than
PASS, and both turn *negative* under the tree family — `trajectory_signal`
reaches −0.016 on market-value growth there. Improvement in production, and
growth in minutes, are not information about future appreciation that the price
and the age do not already carry.

**`age_curve_deviation` is the strongest post-hoc signal found**, and at +0.0318
on market-value growth it is three times what `comp_residual` manages against
the same baseline (+0.0105), with the direction correct in every fold on every
outcome it passes. That is the one genuinely encouraging result in 6b, and it
comes with two qualifications that are not small: it does not survive a change of
model family (tree: +0.0154, WEAK, and negative on two outcomes), and it fails
materially on transfer fee given a sale, where there is one scoreable fold.

### 20.2 The dissociation worth more than any of the three

`age_curve_deviation` has the **largest nested increment** of the three signals
and the **worst backtest outcome** of any strategy in the phase except buying the
most expensive players.

| Strategy | Nested increment | Backtest median log growth | Mean age selected |
| --- | ---: | ---: | ---: |
| `age_curve_deviation` | **+0.0318** | **−0.141** | 27.0 |
| `playing_time_growth` | +0.0043 | +0.244 | 26.0 |
| `trajectory_signal` | +0.0021 | +0.180 | 26.0 |
| `cheapest`, for scale | — | +0.876 | 22.7 |

Ranking on the ageing-curve deviation alone selects 27-year-olds who are
outperforming their curve, and 51% of that portfolio loses value over the two
years. The signal is real *at the margin* — it adds information to a model that
already holds price and age — and it is a bad ordering *on its own*, because
what it selects for is not what a club is buying.

This is Phase 6's lesson restated with a signal that makes it unmissable: a
nested increment and a portfolio outcome answer different questions, and the
second is the one a recruitment decision runs on. A project that reported only
the first would have concluded that the ageing-curve deviation was 6b's success.

### 20.3 Who these signals cannot see

Both composites difference against a previous season, so they are null in a
player's **first observed MLS season**:

| Signal | Coverage | Missing rows | Of which first-season | Mean age scored vs missing |
| --- | ---: | ---: | ---: | --- |
| `trajectory_signal` | 76% | 779 | **100%** | 27.9 vs 25.7 |
| `playing_time_growth` | 76% | 779 | **100%** | 27.9 vs 25.7 |
| `age_curve_deviation` | 82% | 583 | 28% | 27.3 vs 28.0 |

**A trajectory signal cannot see the newest arrivals**, who are 2.2 years younger
than the players it can see and are much of the group a recruitment tool exists
to find. That is a property of the signal class on this data, not of the
implementation: there is no previous season to difference against, and no amount
of engineering creates one. `age_curve_deviation` is largely free of it, needing
only a current observation, which is a further point in its favour.

### 20.4 Part B — the growth target, and the expectation that held

§19.2 recorded in advance that R² would fall. It did, on every specification —
and the margin over the target's own naive baseline more than doubled.

| Target | Best model | R² | Naive baseline | **Margin** | Folds + | Target SD |
| --- | --- | ---: | ---: | ---: | :---: | ---: |
| `level` | LightGBM | 0.7145 | 0.6077 | +0.1068 | 5/5 | 0.896 |
| `growth` | LightGBM | 0.4209 | 0.2092 | **+0.2116** | 5/5 | 0.629 |
| `growth_residual` | LightGBM | 0.2531 | **−0.0318** | **+0.2849** | 5/5 | 0.551 |
| `cohort_growth` | LightGBM | 0.3108 | 0.1487 | +0.1622 | 5/5 | 0.582 |

**The fitted slope of T+2 compensation on T compensation is 0.75–0.78, not 1**,
stable across all five folds. That single number explains why both `growth` and
`growth_residual` were worth building: fixing the slope at 1 leaves a systematic
function of the current salary inside the target, and its naive baseline stays at
0.209. Fitting the slope removes it, and the baseline collapses to −0.032 —
worse than predicting the mean, which is what a genuinely de-persisted target
should do to a previous-salary bar.

`cohort_growth` sits between them. Subtracting an age-and-position cohort median
removes league inflation and the standard young-player contract path, but it
does not remove the level effect that the fitted slope does, so its baseline
stays at 0.149.

### 20.5 Part C — the comparison is the finding (§19.3)

The level target's R² of 0.715 and the growth-residual target's 0.253 are not two
measurements of model quality. They are one measurement of how much of each
target was already known.

**Knowing a player's current salary explains 61% of his salary two years later
and none of his salary growth** — same players, same features, same folds. That
is the demonstration. The persistence Phase 5 flagged from DISCOVERY §8.2 was
never a nuisance the model overcame; it was most of what the level target's R²
was made of, and **+0.107 was always what was being learned.**

Restating both results in the comparable unit:

- level target: the model beats "know his current salary" by **+0.107**;
- growth-residual target: the model beats the same bar by **+0.285**.

The second is the better model on the same data, and it scores less than half
the R². §19.2 was written so that sentence could be made without it looking like
a rescue.

**What this does not change.** The growth target is a better *specification*, not
a new capability. It does not touch the Phase 6 gate result, whose backtest ran
on market-value growth and not on compensation at all; it does not make the
undervaluation signal larger; and a 0.285 margin on a target with a standard
deviation of 0.55 log points is still a modest quantity. It is recommended for
Phase 7 as the Track 1 target because it makes the reported number mean what a
reader will assume it means, which the level target did not.

### 20.6 What data would change the answer

Informed by which signal came closest (`age_curve_deviation`, and it is the one
needing no previous season) and by what the growth target showed (the binding
constraint is signal, not target specification).

| Unavailable source | What it would most plausibly move | Why, specifically |
| --- | --- | --- |
| **A player's record before he arrives in MLS** — performance in his previous league, and enough of it to compute a trajectory | **`age_curve_deviation` on the first-season population**, and it would give the two change-based signals that population at all | *Promoted to the top of this table after Phase 6c.* This is no longer a general wish for more features: there is a **specific population** — the 22% of player-seasons in a first MLS season, which appreciates where the rest declines (+0.101 against −0.148) and breaks out at 28% against 16% — and a **specific signal** that is roughly **three times larger** on it (+0.0674 against +0.0231 on market-value growth, direction correct in every fold). That estimate rests on two scoreable folds and cannot be tested at this panel size, which is precisely why more of this data, rather than more of any other, is what would settle it. See §21.3 |
| **Defensive and progressive counting stats** — tackles, interceptions, progressive carries and passes, pressures | `age_curve_deviation` and `trajectory_signal`, most of all for defenders | ASA's `goals added` is the only broad measure here, and §4.7 already showed the score orders centre-backs *better* than wingers (0.62 vs 0.46) on a feature set with almost no defensive counting. The ageing curve is fitted on `ga_total_p90`, so for a centre-back it is a curve through a thin proxy. This is the single largest gap and the one most likely to make trajectory work, because production deltas for a defender are currently near-noise |
| **Contract history** — signing date, length, option years, expiry | The growth target and `comp_residual`, decisively | A salary jumps when a contract is renegotiated, not when performance changes, and the T+2 horizon straddles a typical MLS contract cycle. Contract year would explain a large share of the compensation growth that the model is currently attributing to player characteristics — it might *shrink* the +0.285 margin, and that would be the correct answer rather than a worse one. It is also the most direct route to separating "underpaid" from "recently signed" |
| **Roster designations** — DP, U22, TAM, homegrown, international slot | `comp_residual`'s direction, and the age confound behind it | Phase 6 found overpaid players appreciate, and Phase 6b's age control explains most of it. A DP flag and a U22 flag would explain much of the rest directly: a U22 player is *structurally* paid below his performance and *structurally* likely to be sold. §6 derives proxies for two of these and labels them `_estimated`; the real designations would turn a confound into a feature |
| **Injury and availability data** | `playing_time_growth`, which is currently uninterpretable | Minutes fall for two unrelated reasons — a club's judgement and a hamstring — and this data cannot tell them apart. That is the most likely reason the signal is null: it is a mixture of the most informative variable available and pure noise, in unknown proportion. Separating them is a prerequisite for the signal, not an improvement to it |
| **Transfer fees paid, for incoming players** | The backtest, and every ROI claim currently forbidden | Brief §29's prohibition binds only because acquisition cost is unobserved. With it, "simulated value creation" becomes an actual return and the budget constraint becomes real rather than a compensation stand-in |

**The ranking is deliberate.** Pre-MLS history first, because Phase 6c turned a
general "more features would help" into a named population, a named signal and a
measured effect size that only more of *that* data can confirm or kill — which is
a better-specified request than anything else on this list. Counting stats second
because they would improve the one signal that worked and the one that is closest
to working. Contract history
second because it is the most likely to *reduce* a headline number, and a project
whose data wishlist is ordered by how much each item would flatter it is not a
wishlist. Injury data is placed where it is because it does not add a signal — it
makes an existing one interpretable, which is a different and less exciting kind
of gain.

**What would not help.** More seasons of the same columns. The constraint Phase 5
identified and Phase 6b confirms is information, not sample size: the growth
target changed the specification and the increment stayed modest, three new
signals found essentially nothing, and the one that found something did not
survive a change of model family. Another five seasons would narrow the
intervals around the same conclusion.

---

## 21. Phase 6c — the detection floor and the coverage gap

**Post-hoc throughout**, reported alongside the pre-registered Phase 6 result and
the Phase 6b exploration. Neither part re-specifies anything, and neither
searches for a positive finding: both exist to say more precisely what the
negative one does and does not establish.

### 21.1 Part 1 — what this design could have seen

The project's central claim is a negative, and the standing objection to a
negative is that the evaluation lacked the power to see a real but modest edge.
That objection deserves a number.

**Assumptions**, stated because the result means nothing without them: two-sided
α = 0.05, power = 0.80, a paired *t* test on season-level differences — paired
because both portfolios are drawn from the same population in the same year and
face the same market — with the standard deviation estimated from those same
five differences, on four degrees of freedom. The floor therefore has its own
confidence interval, and it is wide.

| Comparison | Observed | **Detection floor** | Floor's 95% interval | Floor ÷ observed | *p* |
| --- | ---: | ---: | :---: | ---: | ---: |
| model vs `cheapest` | +0.041 | **0.540** | [0.32, 1.55] | **13.3×** | 0.79 |
| Opportunity Score vs `cheapest` | −0.072 | 0.378 | [0.23, 1.09] | 5.3× | 0.52 |
| model vs `random` | +1.015 | 0.437 | [0.26, 1.25] | 0.43× | **0.001** |
| `age_curve_deviation` vs `cheapest` | −1.017 | 0.419 | [0.25, 1.20] | 0.41× | **0.001** |

**The sentence this produces, and it belongs beside the finding rather than in
an appendix:** *given this design, an edge smaller than 0.54 log points of
market-value growth — a 72% difference in end-of-window value — would not have
been distinguishable from zero.* On a twenty-player portfolio at the median
selected market value of €675,000 that is roughly €9.7m, as an illustration with
the arithmetic shown rather than as a valuation.

**This lands badly for the evaluation and is reported as it landed.** The floor
is thirteen times the effect in question. **This design can rule out a large edge
and cannot rule out a useful one**, so the negative finding means *no large
effect was detectable*, not *no effect exists* — a limitation of the evaluation,
not a property of the signal.

The design is not powerless, which matters for reading the above: it separates
the model from random selection at *p* = 0.001, and it separates the
ageing-curve ordering from the cheapest-players rule at *p* = 0.001 in the other
direction. It has power for large effects and none for the one at issue.

A player-level calculation gives 0.351 on 99 players per strategy. It assumes
independent players and they are not — the same players recur across seasons and
the two portfolios overlap — so it is an **optimistic bound**, reported as one
rather than averaged with the honest figure.

### 21.2 The fit-increment arm

The nested tests are better powered relative to their effects — floors of 0.006
to 0.035 against increments up to +0.063 — and not uniformly. Selected:

| Signal | Outcome | Observed | Floor | Above its floor? |
| --- | --- | ---: | ---: | :---: |
| `comp_model_margin` | compensation growth | +0.0631 | 0.0311 | **yes** |
| `pred_log_mv_growth` | market-value growth | +0.0445 | 0.0346 | **yes** |
| `age_curve_deviation` | market-value growth | +0.0318 | 0.0234 | **yes** |
| `comp_model_margin` | market-value growth | +0.0233 | 0.0254 | no |
| `comp_residual` | market-value growth | +0.0105 | 0.0293 | **no** |

Three of these PASS verdicts describe effects below their own detection floor.
That has its own section — **§22** — because it is the most useful thing the
power calculation found and a reader should be able to locate it.

### 21.3 Part 2 — the first-season coverage gap

Phase 6b found the two composite signals null in a player's first observed MLS
season. Phase 6c measures what that costs.

**It is not a random 22% of the population.**

| | First season | Every other season |
| --- | ---: | ---: |
| Rows in the scored folds | 535 | 1,907 |
| Mean age | 25.5 | 27.7 |
| Mean log market-value growth | **+0.101** | **−0.148** |
| Breakout rate | **0.281** | **0.160** |
| Fee-bearing sale rate | 0.202 | 0.185 |

The population the change-based signals cannot see **appreciates where the rest
declines and breaks out at nearly twice the rate.** A signal blind to it is not
merely less complete; it is blind in the one place the question is live, and its
null verdict is a verdict about the other population. Every Phase 6b null is now
stated that way.

**What was closed.** `age_curve_deviation` is level-based — this season's
production against a curve fitted on earlier seasons' players — so a first MLS
season supplies everything it needs. It already reaches **94.4%** of those rows,
essentially its coverage everywhere else, and evaluated on that stratum
separately:

| Stratum | Outcome | Increment | Folds | Direction | Detection floor |
| --- | --- | ---: | :---: | :---: | --- |
| first season | market-value growth | **+0.0674** | 2/2 | 2/2 | **not computable** |
| first season | breakout | **+0.0142** | 2/2 | 2/2 | **not computable** |
| not first season | market-value growth | +0.0231 | 4/4 | 4/4 | 0.0209 — **cleared** |
| not first season | breakout | +0.0030 | 3/4 | 4/4 | 0.0060 — not cleared |

**The signal is roughly three times larger on the population the others cannot
see.** That is a material finding about the coverage gap and is reported as
prominently as a null would have been.

**And it is measured on two folds.** Splitting the population splits the folds,
and two is too few to compute a detection floor at all — so the larger estimate
is *suggestive and not established*, while the smaller non-first-season increment
of +0.0231 does clear its floor of 0.0209 and is. Part 1 is applied to Part 2
here rather than kept in its own section, because a thin stratum with a large
point estimate is exactly what a detection floor exists to catch.

**What was not closed, and why no variant was built.** Trajectory and
playing-time growth are differences across consecutive seasons: the change *is*
the signal. A level substitute — current production, or a first-season minutes
share — would be a different signal wearing the same name, and would appear to
close a gap that stayed open. None was constructed.

**What remains uncovered.** Both composite signals remain blind to every
first-season player: 22% of the scored population, and the half of it that
appreciates. Their Phase 6b null verdicts apply to the covered population
specifically. Closing this needs data the project does not have — a player's
record before he arrives in MLS — which is the same conclusion §20.6 reaches from
the other direction.

---

## 22. What the pre-registration cost, and why that is the evidence it was real

A named section, because it is the single most useful thing Phase 6c found and
because a finding that criticises the project's own method is exactly the kind
that gets left as an observation inside a subsection nobody reaches.

### 22.1 The finding

**§17.1's materiality threshold of 0.01 sits below the detection floor for 12 of
the 16 nested comparisons it governs.** Three comparisons that the criterion
awarded **PASS** describe effects this design could not have distinguished from
zero:

| Signal | Outcome | Observed | Detection floor | §17.1 verdict |
| --- | --- | ---: | ---: | :---: |
| `comp_residual` | market-value growth | +0.0105 | 0.0293 | **PASS** |
| `comp_model_margin` | market-value growth | +0.0233 | 0.0254 | **PASS** |
| `mv_residual` | breakout | +0.0057 | 0.0065 | **PASS** |

### 22.2 Why it happened: a sign test where a magnitude test was needed

§17.1's rule is *"mean increment > 0 and positive in at least 4 of 5 folds"*.
That is a **sign test**. It asks whether an effect points consistently in one
direction and it never asks whether the effect is larger than the noise the
design carries. A small, genuinely consistent effect and a small effect that is
consistent by chance across five folds produce the same verdict, and with five
folds the second is not a remote possibility — five coin flips land the same way
often enough to matter.

The materiality line of 0.01 was meant to catch exactly this and could not,
because it was chosen as *a quantity a reader would care about* rather than
computed from the design's resolving power. Those are different numbers, and on
this panel the second is two to three times the first.

### 22.3 What was not done about it

**Nothing retroactive.** §17.1 stands exactly as written and the Phase 6 verdicts
stand as awarded. Rewriting a criterion after seeing which results it admits is
the failure mode this project's entire phase-gate structure exists to prevent,
and doing it here — where the rewrite would *tighten* the standard and make the
project look more rigorous — would be the most tempting version of it.

What was done instead: the floor is reported beside every increment, so a reader
can see which PASSes are load-bearing and which are not, and the report marks
each one **above its floor** or **not**.

### 22.4 The lesson, stated as one

**A pre-registered threshold should be a magnitude floor computed from the
design, not only a sign rule with a materiality figure attached to it.** The
power calculation that produces that floor needs no outcome data — it needs the
fold count, the unit of analysis and an estimate of the variance, all of which
were available before Phase 5 ran. It could have been done first, and in any
future work it should be.

### 22.5 Why this is evidence the pre-registration was real

A pre-registration that never binds is decoration. The §17.1 rule bound in Phase
5 — two of three model families failed the compensation bar and were reported
failing it. It bound in Phase 6 — the consequence for Track 1 was fixed before
the result was visible. And now it has bound against the project's own interest,
by admitting three verdicts that a better criterion would have withheld, with
that admission published rather than quietly corrected.

A project that only ever discovers its criteria were exactly right has not tested
them.

---

## 23. Phase 7 gate conditions, pre-registered

Recorded before any product code exists. §17 and §19 stand; these govern the
product layer only.

The Phase 6c gate response set the frame these conditions serve: **the dashboard
is the most visible and least load-bearing part of this project, and it is where
overclaiming will creep back in.** A polished ranking table implies a confidence
this analysis does not support, and the interface has to carry the same caveats
the documents do. Every condition below exists to make that structural rather
than a matter of remembering.

### 23.1 Three numbers appear on the Opportunity Board itself

Not on a methodology tab, not behind a tooltip, not one click away. **On the
page a user reads a ranking from**, visible without navigating anywhere:

1. **The detection floor.** *An edge smaller than 0.54 log points of
   market-value growth — 72% of end-of-window value — would not have been
   distinguishable from zero at 80% power; the observed edge over picking the
   cheapest players is +0.04.*
2. **The interval width.** A calibrated 90% prediction interval spans a factor
   of **4.6** on compensation and **8.7** on market value.
3. **The weighting sensitivity.** Top-20 overlap is **0.96** under input noise
   and **0.38** under a change of component weights — robust to the data,
   fragile to analyst choices.

A test asserts all three are present in the rendered board. If a future edit
moves them to a methodology page, the build fails.

**Addendum, added at the Phase 7 gate.** A fourth number joined them: **110 of
the 559 players in the season cannot be ranked at all**, because three of the
score's five components need an external valuation they do not have, and those
players are cheaper than the ones the board can rank. It had been a note below
the table. It belongs with the other three because it is not a caveat about the
ranking, it is a limit on what the ranking covers — and because it is §10.3's
survivorship finding arriving in the product. The original three-item text above
is left as it was written.

### 23.2 The ranking is shown alongside its own instability

§17.5 requires the overlap figure to travel with the ranking. Phase 7 goes
further because the figure alone understates it: the board **shows how the top
N changes under the alternative weightings** — which players enter, which leave —
rather than reporting a coefficient and asking the reader to imagine it. A
sporting director looking at twenty names is entitled to see how many of them
are an artefact of one weighting choice.

### 23.3 No player-level number is displayed without its uncertainty

Every projected value carries its interval. Every sale likelihood is a **rank or
a decile, never a percentage**, per §17.3. A row the model cannot score is shown
as unscoreable rather than omitted, because omission is a selection the reader
cannot see.

### 23.4 The scouting layer states what the model does not know

Brief §37 requires a data-limitations section per player. Each report names, for
that specific player: whether he is in his first MLS season (in which case the
change-based signals are undefined for him and the §21.3 caveat applies), whether
he has a market-value observation at all, and how wide his own interval is.
Generic limitations belong in the methodology; this section is about him.

### 23.5 Comparables are built point-in-time or not at all

Brief §36 warns against leakage in historical comparisons. A comparable is drawn
using only information available at **the historical player's own prediction
date**, and the subsequent trajectory shown is what happened after it. A
similarity computed on a career aggregate would be a comparison to a player whose
future is already in the features.

### 23.6 The mock professional review may fail

Brief §51: *"if any reviewer identifies a major weakness, DO NOT declare the
project complete."* `FINAL_REVIEW.md` is written to be capable of concluding
that. Where a reviewer's objection cannot be fixed within Phase 7 — because it
needs data the project does not have — the objection is recorded as standing
rather than answered, and the project is declared complete *with that objection
outstanding* rather than complete without qualification.

### 23.7 The honest headline, fixed in advance

The Phase 6c gate response fixed the framing and it is recorded here so the
product layer cannot drift from it:

> The result is not that the signal is weak. It is that the project built an
> apparatus capable of establishing what it could and could not have detected,
> and reported that its own evaluation lacks power for the effect size that
> matters.

Every user-facing surface — README, EXECUTIVE_SUMMARY, the dashboard's overview
page, `FINAL_REVIEW.md` — states the result at that level of precision. "No
undervaluation signal was found" is a **forbidden phrasing** in this project, and
so is any phrasing that implies the negative result is a property of the market
rather than of the design's resolving power.

---

## Reproduction

```
python -m src.data.acquire_asa
python -m src.data.acquire_transfermarkt
python -m src.data.build_interim
python -m src.data.identity
python -m src.data.identity_review --emit-packet   # then adjudicate
python -m src.data.identity_review
python -m src.data.identity                        # re-run to apply verdicts
python -m src.data.survivorship
python -m src.data.quality
python -m src.data.verify_mlspa
python -m src.features.panel
python -m src.features.validate_prediction_date
python -m src.features.missingness
python -m src.features.league_strength_scope
python -m src.features.salary_contamination
python -m src.features.target_power           # BEFORE the threshold is chosen
python -m src.features.build_model_frame
python -m src.features.registry
python -m src.models.train                    # baselines first, then models
python -m src.models.diagnostics              # collinearity, ablation, positions
python -m src.models.report                   # -> reports/model_performance.md
python -m src.evaluation.oos                  # out-of-sample prediction panel
python -m src.evaluation.undervaluation       # the section 17.1 signal test
python -m src.evaluation.opportunity          # the score, and who it can score
python -m src.evaluation.backtest             # brief section 29
python -m src.evaluation.robustness           # brief sections 34 and 48
python -m src.evaluation.growth_target        # Phase 6b Part B, POST-HOC
python -m src.evaluation.power                # Phase 6c Part 1, POST-HOC
python -m src.evaluation.coverage             # Phase 6c Part 2, POST-HOC
python -m src.evaluation.report               # -> reports/business_evaluation.md
python -m src.product.scouting                # -> reports/scouting_reports.json
python -m src.product.dashboard               # -> reports/dashboard.html
pytest
```
