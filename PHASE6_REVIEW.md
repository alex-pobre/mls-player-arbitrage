# PHASE 6 REVIEW — Business Evaluation, Undervaluation Signal, Opportunity Score

**Gate question:** *"Does the signal add information beyond 'pick cheap
players'?"*

**Yes in a nested test, no distinguishably in a shortlist, and the residual that
gave the phase its name points the wrong way until age is controlled.** All
three are answers to the same question and the second is the one a sporting
director is exposed to.

---

## 1. What was completed

### 1.1 The five pre-registered gate conditions

Written into METHODOLOGY §17 before any Phase 6 code existed, and committed
before the first module.

| Condition | Verdict |
| --- | --- |
| §17.1 — the signal must add information **beyond the price level**, nested | **Met.** Largest increment +0.220 R², 5/5 folds; verdicts computed against the pre-registered baseline |
| §17.2 — if neither Track 1 signal passes, Track 1 is a **control** | **Resolved: PRODUCT.** Both Track 1 signals pass; the control framing is not used |
| §17.3 — the Opportunity Score is an **ordering**, not an expectation | **Met.** Ranks only, no currency, every component labelled, the brief's own formula scored and beaten |
| §17.4 — no era comparison without composition matching | **Met.** No era claim is made; the scoreable share is in every backtest row |
| §17.5 — an unstable ranking is **described as unstable** | **Met, and the mean conceals a split.** QUALIFIED at 0.61; 0.94 to noise, 0.41 to weighting |

### 1.2 Deliverables from the implementation plan

| DISCOVERY §12 item | Status |
| --- | --- |
| Historical backtest against the §29 baselines | ✅ 20 strategies, two constraint regimes, 5 seasons |
| Residual undervaluation signal, tested for genuine OOS value (§31) | ✅ 4 signals × 5 outcomes × 2 families × 2 baselines |
| Opportunity Score, every component labelled (§30) | ✅ plus three reduced formulations and the brief's own |
| Stability and robustness (§34, §48) | ✅ weights, seeds, N, breakout threshold, five subgroup axes, bootstrap |

---

## 2. Files created and modified

| File | Purpose |
| --- | --- |
| `src/evaluation/oos.py` | **New.** The out-of-sample prediction panel everything reads |
| `src/evaluation/undervaluation.py` | **New.** §17.1's nested test and §17.2's consequence |
| `src/evaluation/backtest.py` | **New.** Brief §29 |
| `src/evaluation/opportunity.py` | **New.** Brief §30 |
| `src/evaluation/robustness.py` | **New.** Brief §34 and §48 |
| `src/evaluation/report.py` | **New.** `reports/business_evaluation.md` |
| `src/utils/jsonio.py` | The class detector for the Phase 5 encoder fault |
| `src/data/quality.py` | DQ-022, blocking |
| `src/models/design.py` | `selected_rows`, `prediction_matrix`; `build` attaches `frame_view` |
| `src/models/train.py` · `diagnostics.py` | Their duplicate row selections removed |
| `config/config.yaml` · `config.overlay_off.yaml` | The `evaluation` block — every §17 threshold |
| `tests/test_evaluation.py` | **New.** 65 tests |
| `tests/test_models.py` | 12 more, for the encoder class |
| `METHODOLOGY.md` | §17 pre-registration, §18 results |
| `README.md` · `MODEL_CARD.md` · `EXECUTIVE_SUMMARY.md` | Phase 6 results, and six stale Phase 5 figures corrected |

---

## 3. Tests run

**356 passing**, up from 281 at the Phase 5 gate.

The new tests target populations and naming rather than metrics, because a wrong
hit rate is visible and a wrong population is not:

- **The ranked population includes players whose outcome was never recorded.**
  If it did not, the backtest would be selecting on a property correlated with
  the outcome it measures.
- **A post-hoc baseline cannot satisfy a pre-registered verdict** — asserted
  directly against §17.2's resolver.
- **A strategy whose ranking column is absent reports that it did not run**,
  rather than reporting zeros.
- **The breakout threshold reproduces the Phase 4 label**, including the exact
  doubling that a log-difference comparison drops.
- **A formulation called ASA-only contains no component requiring the overlay.**
- **No numpy scalar reaches a serialiser through `default=str`**, parsed rather
  than grepped.

**The ASA-only tier was re-verified end to end through Phase 6** — see §5.4,
which is where it stopped being a formality.

---

## 4. Results

### 4.1 The gate question has three answers

| Measurement | Result | Reading |
| --- | --- | --- |
| Nested increment over price (§17.1) | **+0.220 R²** on market-value growth, 5/5 folds | The signal exists |
| Portfolio backtest against `cheapest` (§29) | **+0.917 vs +0.876** median log growth | Not distinguishable at 20 players |
| Once age is in the baseline | residual increment **+0.031 → +0.011** | Two-thirds of it was age |

The nested test is the sharper instrument and it says yes. The backtest is the
one that resembles a decision and it says the edge over a naive budget rule is
inside the noise. Both are reported at the same volume.

### 4.2 The compensation residual points the wrong way

**The single most important result in the phase, and it is negative.**

`comp_residual` clears §17.1 on market-value growth (**+0.031**, 5/5 folds,
material) and breakout (**+0.014**, 5/5, material) — and its fitted coefficient
is **positive in 5 of 5 folds on every outcome it passes.** Players paid *more*
than their performance implies are the ones who appreciate, get sold and break
out. That is the reverse of the undervaluation story the residual exists to
express.

An increment in R² is direction-agnostic. A table showing only the increment
would have reported this as a success, and §17.1's direction column exists so
that it cannot.

**The mechanism, diagnosed post-hoc and labelled twice as post-hoc.** MLS pays
veterans more, so a young player's performance-implied compensation is low, his
residual is high, and young players appreciate.

| Baseline | Increment | Folds + | Direction correct |
| --- | ---: | :---: | :---: |
| Price alone — **the pre-registered test** | +0.0307 | 5/5 | **0/5** |
| Price **and age** — a diagnostic added afterwards | +0.0105 | 4/5 | **5/5** |

Roughly two-thirds of the apparent signal was age; a real, much smaller one
survives beneath it, pointing the right way. The §17.1 verdicts remain the ones
computed against the pre-registered baseline. A criterion is not re-specified
because a result was surprising — and the age control is labelled post-hoc
precisely because it *improves* the story.

### 4.3 The market-value residual carries nothing

`mv_residual` fails or is immaterial on every outcome under both baselines. The
compensation residual works and the market-value one does not, which is what
§10.2's circularity warning predicts: a Transfermarkt valuation is already partly
a model of age and performance, so its residual has been spent before this
project sees it. A salary is set by a bargaining process carrying reputation,
negotiation, roster mechanics and contract timing as well.

**This is the project's clearest answer to brief §32.** Salary contains
information about future value beyond observable on-field performance. A
third-party valuation, for this purpose, does not.

### 4.4 §17.2 — Track 1 is a product

| Signal | Best outcome | Increment | Folds + | Direction |
| --- | --- | ---: | :---: | :---: |
| `comp_residual` | market-value growth | +0.031 | 5/5 | 0/5 — inverted |
| `comp_model_margin` | compensation growth | **+0.077** | 5/5 | **5/5** |

`comp_model_margin` — Track 1's prediction minus the naive fitted baseline's,
per player — is the clean one: +0.077 R² on compensation growth and +0.021 on
market-value growth, direction correct in every fold under both baselines.

The verdict is narrower than the word "product" suggests, and the review states
it narrowly: Track 1's R² of 0.715 is still 94% one feature family, its headline
is still the **+0.107** margin, and §17.2 establishes only that the residual is
not empty.

### 4.5 The backtest (brief §29)

Twenty slots per season, 2019–2023. Compensation budget = 20× the season's
median in-population compensation ($6.5m in 2019 rising to $9.5m in 2023), so
the constraint means the same thing as the league inflates.

| Strategy | Median log MV growth | Breakout | Fell | **Scoreable** | Age |
| --- | ---: | ---: | ---: | ---: | ---: |
| Model predicted growth | **+0.917** | 0.656 | 0.10 | 0.99 | 21.4 |
| `cheapest` — the gate's opponent | +0.876 | 0.571 | 0.18 | **0.63** | 22.7 |
| Opportunity Score | +0.805 | 0.610 | 0.10 | 1.00 | 23.7 |
| `youngest` | +0.531 | 0.466 | 0.29 | 0.93 | 19.2 |
| `random` | −0.098 | 0.195 | 0.52 | 0.59 | 27.2 |
| `highest_performance` | −0.166 | 0.202 | 0.54 | 0.69 | 27.7 |
| `highest_goals_p90` | −0.300 | 0.120 | 0.59 | 0.60 | 27.7 |
| `highest_current_market_value` | −0.533 | 0.063 | 0.76 | 0.95 | 25.6 |

**Four things matter more than the ordering.**

**The scoreable column.** `cheapest` has a measurable outcome for 63% of its
picks against the model's 99%. They are not scored on the same population, so
part of the 0.041 gap is a difference in who can be measured at all. §17.4 puts
that column in this table for exactly this reason, and it is the most likely way
for this backtest to mislead.

**The bootstrap intervals overlap heavily.** Model +0.956 [+0.704, +1.229];
`cheapest` +0.820 [+0.520, +1.114]; random −0.035 [−0.247, +0.212]. The model
beats chance comfortably and beats cheap marginally, and only the first is
claimed.

**Ranking on current performance destroys value.** Every performance-ranked
baseline is negative and current market value is −0.533 with 76% of the
portfolio falling. The best current performers are older and already priced.
This is the arbitrage premise as its contrapositive, and it is the most robust
result in the phase.

**No ROI is claimed anywhere.** Acquisition costs are not observable, so the
budget is a compensation budget and every currency figure is **simulated value
creation**. On that measure `youngest` leads at €34.1m, the model at €31.2m and
`cheapest` at €14.5m — with top-contributor shares of 0.32, 0.26 and 0.29, which
is why the total is not the headline.

### 4.6 The Opportunity Score (brief §30)

An **ordering**, per §17.3. Brief §30's `P(breakout) × projected value − cost` is
built and backtested rather than dismissed, and finishes at **+0.271** against
the rank composite's +0.805. Its two defects were named in advance: the
probability is not calibrated, and `cost` must stand in for an unobserved fee.

**Three findings that do not flatter it, reported anyway.**

1. **It loses to its own best component.** `growth_only` +0.917 against the
   composite's +0.805. The weighting costs 0.11 of log growth.
2. **Its largest component correlates 0.64 with picking cheap players**
   (`value_growth_rank` ~ `acquisition_cost_rank`, Spearman 0.636). A composite
   whose components agree that strongly is one component with a committee.
3. **It scores 59–80% of the population and the rest are systematically
   cheaper** — $678k mean compensation scoreable against $420k unscoreable in
   2019.

**Re-weighting it to win would be fitting the only test set the project has.**
Selecting the weighting prospectively — before each season, whichever
formulation worked on the seasons already finished — returns **+0.786** against
the fixed default's **+0.805** and a hindsight bound of **+1.008**. Choosing from
history does not beat leaving it alone. The formulations are not distinguishable
on five seasons, and the gap to hindsight is the size of the overstatement a
reader would have been handed if the winner had been picked off the backtest
table.

### 4.7 Stability (brief §48)

**QUALIFIED** — mean top-20 overlap 0.61, between the pre-registered 0.50 and
0.75.

**And the mean averages two answers.** 0.96 stable to input noise, **0.38**
stable to how the components are weighted. On the weighting dimension alone the
ranking is specification-sensitive, and that is the dimension a reader choosing a
shortlist is exposed to. The pre-registered verdict stands as written and the
split is printed beside it, because letting a mean of two numbers stand in for
two numbers is what this project criticises elsewhere.

Across the population the score is positively associated with subsequent growth
in **every** subgroup — season (0.42–0.65), position (0.46–0.62), age band
(0.41–0.48), compensation tier (0.33–0.46), market-value tier (0.44–0.62),
negative nowhere. Shortlist nesting is exact: every top-10 inside its top-20,
every top-20 inside its top-40. Breakout hit rates hold at 1.5× and 3× as well as
2× (0.72 / 0.61 / 0.41 against population rates of 0.29 / 0.19 / 0.09), so the
conclusion is not about the number 2.

---

## 5. Faults found in this phase's own work, and in earlier phases

### 5.1 Two documents were quoting a run that no longer existed

`MODEL_CARD.md` and `EXECUTIVE_SUMMARY.md` carried Phase 5 figures from before
the §5.2/§5.3 fixes: interval coverage 79.6%/90.0% against the committed
78.4%/89.7%, Track 2 76.8%/88.2% against 77.9%/88.4%, width ×4.5 against ×4.6,
Brier skill +0.042 against +0.041, calibration gap 26pp against 0.180, largest
implied fold trend 0.043 against 0.038. "Isotonic recalibration halves the gap"
was wrong in kind as well as in digits — it doubles the skill and moves the worst
gap 0.180 → 0.159, an improvement and not a fix.

No conclusion moved. The standing rule is that every published figure is
reproducible from committed code, and six were not.

### 5.2 A formulation named for a tier it could not run in

There was one reduced Opportunity Score formulation, called `asa_only` because it
used no market-value column. Its sale-likelihood component is built from
Transfermarkt *transfer* records, so it did not exist on the tier it was named
for — and nothing caught it, because the primary tier runs it happily. Found by
running the ASA-only tier rather than by reasoning about it.

Components now declare `needs_market_value` and `needs_transfermarkt`
separately, there are two formulations named for what each needs, and tests
assert the invariant.

### 5.3 Three §29 baselines reported zeros instead of nothing

`highest_performance`, `highest_goals_p90` and `salary_adjusted_performance`
selected no players, because the panel was not carrying their performance
columns. Every pooled figure was then a mean of an empty list rendered as `0.0`,
which reads in a table as *this strategy produced no growth* rather than *this
strategy did not run*. With the columns carried, all three are strongly negative
— which is a finding, and it was invisible.

### 5.4 One quantity, two definitions, in the same document

The breakout-sensitivity table derived its hit from log1p differences against
`log(multiple)` and disagreed with the Phase 4 label on **49 of 1,434 rows** —
every one a player whose value doubled *exactly*, because `log1p(2v+1) −
log1p(v+1)` falls ~1e-7 short of `log(2)` and Transfermarkt publishes round
numbers. One-directional, and it moved the population rate from 0.190 to 0.156.
Now reconstructed the way `targets.py` builds the label, with a test asserting
exact agreement.

The same table had silently lost its Opportunity Score column, because
`backtest.STRATEGIES` is populated by a function `robustness.py` never called. A
hole rendered as an em dash is indistinguishable from a measured zero.

### 5.5 `Design.frame_view` drifted exactly as its own comment predicted

It was the caller's responsibility, with a comment explaining that re-deriving
the row selection in two places is how copies drift apart. Phase 6 became the
second consumer, forgot, and fitted the naive baseline on a column of NaN. The
selection now lives in one function and `build` attaches it. Phase 5's results
are unchanged — same rows, same order.

### 5.6 The Phase 5 encoder fault, closed as a class

Per the gate response. Two rules of different kinds: value-based, which needs no
schema and would have caught the original `"False"` under any key; and
schema-based, over declared boolean fields. DQ-022 runs both over every generated
document at ERROR severity.

Writing it found that the `default=str` rule had to be **parsed rather than
grepped** — three modules quote the broken call while explaining it — and that
there is a second variant with no string in it at all: `numpy.float64` is a
`float` subclass, so it never reaches a `default=` hook, and a NaN among them is
written as the bare token `NaN`, which Python reads back and a strict reader
rejects. Five `json.dumps` calls in `src/` still leave `allow_nan` at its
default; no document currently carries one.

---

## 6. Assumptions made

- **The nested comparison's primary estimator is regularised linear.** The
  quantity is a small increment and a low-variance estimator measures a small
  quantity better. §17.1 did not name a family; a gradient-boosted variant runs
  alongside and the two disagree on four of the smaller comparisons, which is
  reported.
- **Signals are computed from 2017 with two training seasons**, so the first
  scored fold has earlier rows to fit the nested comparison on. Those rows are
  never scored. Without it the §17.1 test would lose a fold to an accounting
  artefact.
- **The budget is 20× the season's median compensation.** A defensible scale, not
  a sourced club budget, and it binds on only two strategies.
- **The seed-stability check perturbs component ranks rather than refitting.**
  It bounds the ranking's sensitivity to small input changes, which is what §48
  asks; it is not a measurement of a seed's exact effect.
- **`top_contributor_share` is computed over positive contributions only**, so a
  portfolio whose gains are concentrated is visible even when its losers are not.
- **The bootstrap resamples players within season**, not seasons. With five
  seasons a season-level bootstrap would be an artefact of five numbers.

---

## 7. Unresolved issues and risks

1. **The model's edge over "pick cheap players" is inside the bootstrap
   interval.** +0.917 against +0.876 with overlapping intervals, on portfolios
   whose scoreable shares are 99% and 63%. The honest claim is that the model
   beats chance; it is not established that it beats a naive budget rule.
2. **The compensation residual is an age proxy in its raw form**, and the fix is
   a post-hoc control. Anything downstream that uses `comp_residual` without age
   in the baseline will reproduce the inverted direction — which is why the
   component note says so and points at §18.2.
3. **The Opportunity Score loses to its own best component**, and correcting
   that by re-weighting would be fitting the test set. Left as measured. A
   fold-based weight selection is the Phase 7 candidate, and the prospective
   experiment says it may not help.
4. **The score's ranking is specification-sensitive on the weighting dimension**
   (0.38 overlap). Individual names are published with that figure attached, not
   as recommendations.
5. **The ASA-only tier produces a complete deliverable worth very little**
   (+0.104 against `cheapest` at +0.876, 0.10 top-20 overlap with the full
   score). The tier satisfies Phase 1 gate condition 2 and does not satisfy a
   sporting director.
6. **`transfer_fee_given_sale` has one scoreable fold.** Pre-registered,
   reported, underpowered, and no verdict from it is load-bearing.
7. **The per-row normalised interval has an extreme tail** — 90% multiple median
   ~12, 99th percentile past 1,000. Those rows carry an interval with no
   information, and the score ranks them last for certainty rather than
   excluding them.
8. **Everything here is 2,442 rows in five folds, 68–72% of which are players
   the training folds have seen.** The fold spread remains a lower bound on
   uncertainty, as Phase 5 said.

---

## 8. Acceptance criteria

| Criterion | Status |
| --- | --- |
| Gate conditions pre-registered before any Phase 6 code | ✅ METHODOLOGY §17, committed first |
| Signal tested against the price level, not standalone | ✅ nested, both baselines, direction reported |
| §17.2's consequence applied as written | ✅ resolved to PRODUCT, stated narrowly |
| Backtest against every §29 baseline | ✅ 20 strategies, all running |
| No ROI claimed without observable acquisition costs | ✅ compensation budget, simulated value creation |
| Opportunity Score interpretable, components labelled | ✅ manifest generated from the definitions |
| Brief §30's formula investigated rather than assumed away | ✅ built, backtested, beaten |
| Alternative formulations compared (§34) | ✅ five, plus a prospective selection procedure |
| Ranking stability reported against a pre-set threshold (§48) | ✅ QUALIFIED, with the split that the mean hides |
| Stability across seasons, positions, ages, tiers | ✅ positive in every subgroup |
| ASA-only tier still produces a complete deliverable | ✅ and its worth is now quantified |
| Tests | ✅ **356 passing** |

**Phase 6 meets its acceptance criteria.**

---

## 9. Gate question: *"Does the signal add information beyond 'pick cheap players'?"*

**Data engineer.** Yes, and what I would point at is that the phase found five
faults in the layer beneath it and two in its own — including one quantity
defined twice in one document, and three baselines that reported zeros when they
had not run. The one I would want remembered is the ASA-only formulation named
for a tier it could not run in: it worked perfectly on the tier we test, and the
only thing that found it was running the tier we don't.

**Data scientist.** Yes on the nested test and I would not lead with it. The
result I would defend is the direction column: `comp_residual` cleared a
pre-registered bar with its coefficient inverted in every fold, and every table
in this project that reports an increment now reports a sign beside it. The
result I would want challenged is +0.917 against +0.876 — the intervals overlap,
the populations differ, and the sentence "the model beats picking cheap players"
is one I would not write.

**MLS sporting director.** The finding I would act on is not the score. It is
that ranking on current performance *loses* money — every performance baseline
negative, and buying the highest-valued players costs you 76% of the portfolio
in value. That changes how I brief my scouts tomorrow. The score itself I would
use as a shortlist ordering with the caveat attached, and I would want to know
that changing its weights changes two-thirds of the names.

**Hiring manager.** What reads well is that the phase pre-registered a
consequence it did not want, then reported the result that made its own headline
signal look worse — the residual is an age proxy, the composite loses to its own
component, and the fallback tier is nearly worthless. What I would push on is
§7.1: if the edge over a naive budget rule is inside the bootstrap interval, then
the honest one-line summary of this project is "a well-built system that beats
chance and has not yet been shown to beat a simple rule", and I would want to see
that sentence in the executive summary rather than inferred from a table.

---

## 10. What should be changed before proceeding

1. **The Phase 7 dashboard must not present the top 20 as recommendations**
   without the 0.38 weighting-overlap figure beside them (§17.5).
2. **Every displayed prediction carries its interval**, and the row is flagged
   where the normalised interval is uninformative.
3. **The scouting layer must state the age confound wherever the compensation
   residual appears.** Raw, it points the wrong way.
4. **The comparable-player and explainability layers should use
   `comp_model_margin`, not `comp_residual`** — same track, cleaner direction,
   larger increment.
5. ~~**Put §7.1's sentence in the executive summary in those words.**~~ Done in
   this phase rather than deferred — `EXECUTIVE_SUMMARY.md` §7 now opens with
   it. The hiring manager was right that it was inferable rather than stated,
   and a one-sentence fix does not need a phase gate.
6. **Do not re-weight the Opportunity Score on Phase 6 evidence.** The
   prospective experiment shows the formulations are not distinguishable on five
   seasons.

---

**STOP.** Phase 6 is complete and awaits the gate decision.
