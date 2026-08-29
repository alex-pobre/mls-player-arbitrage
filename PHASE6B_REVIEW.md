# PHASE 6b REVIEW — Post-hoc signal and target exploration

**This phase has no gate question of its own.** It is a post-hoc exploration
run before Phase 7, and its purpose is to establish whether the Phase 6
conclusion survives a deliberate attempt to beat it.

**It does.** Two of three new signals carry nothing, the third is real at the
margin and a bad ordering on its own, and the growth target improves the
*specification* without changing the finding. METHODOLOGY §19.5 recorded that
reading before the run.

---

## 1. What was completed

### 1.1 The conditions, and how each was met

| Condition | How |
| --- | --- |
| Everything labelled post-hoc, reported **alongside** the Phase 6 result | §19 and §20 in METHODOLOGY; §5 of the generated report, under a block-quoted warning; `phase: "6b"` on every signal record |
| No pre-registered result replaced | `track_1_verdict` filters on `phase == "6"`; a test asserts a passing 6b signal cannot make Track 1 a product |
| Same evaluation as Phase 6 | Same nested test, same folds, same backtest, same §17.1 thresholds — reused unchanged and deliberately not duplicated into the 6b config |
| **Age in the baseline from the start** | `price_and_age` is the primary 6b baseline in config, not a control added afterwards. Price-only is reported second, for continuity |
| Direction reported, not just magnitude | Every 6b row carries its coefficient-sign count |
| All signals and both targets reported regardless of outcome | Three signals × five outcomes × two families × two baselines, and four target specifications, all in §5 of the report |
| No hyperparameter search, no model-class expansion | Phase 5's grid unchanged. The ageing curve is a quadratic — the least flexible thing that can be called a curve — chosen in config before it was fitted |
| Anything tried appears in the write-up | §2 below lists everything, including the two things that did not work as intended |

### 1.2 Files

| File | Purpose |
| --- | --- |
| `src/evaluation/signals.py` | **New.** Part A — the three signals and their coverage note |
| `src/evaluation/growth_target.py` | **New.** Parts B and C — four target specifications |
| `src/evaluation/oos.py` | Part A signals into the panel; `train_pool` hoisted so the ageing curve sees the training seasons |
| `src/evaluation/undervaluation.py` | 6b signals registered; `phase` on every record; §17.2 filtered |
| `src/evaluation/backtest.py` | Three 6b strategies, with bootstrap intervals |
| `src/evaluation/report.py` | §5, post-hoc, with Phase 6 tables filtered to Phase 6 |
| `config/config.yaml` · `config.overlay_off.yaml` | The `exploration` block |
| `tests/test_evaluation.py` | 15 more tests |
| `METHODOLOGY.md` | §19 pre-registration, §20 results including "what data would change the answer" |

**371 tests passing**, up from 356.

---

## 2. Everything that was tried

§19.4 makes this list binding. Nothing was run that is not here.

**Signals (3):** `trajectory_signal`, `playing_time_growth`,
`age_curve_deviation` — each against five outcomes, two model families and two
baselines, and each as a backtest strategy with a bootstrap interval.

**Targets (4):** `level`, `growth`, `growth_residual`, `cohort_growth` — each
over five folds with ridge, elastic net, LightGBM and two baselines.

**Two things that did not work as intended, and were kept as they are:**

1. **The ageing curve produces no signal for attacking midfielders** in three of
   five folds — 88, 112 and 144 training rows against a 150 floor set in config
   before anything was fitted. Lowering the floor to include them was available
   and was not done; the floor was chosen in advance and AM's players go
   unscored, which is the honest outcome of a threshold set beforehand.
2. **`playing_time_growth` and `trajectory_signal` both lose 24% of the
   population** to first-observed seasons. An imputation would have restored the
   rows and invented the signal. Left null and reported.

---

## 3. Results

### 3.1 Part A — two of three carry nothing

Primary baseline (`price_and_age`), linear family:

| Signal | Best outcome | Increment | Folds + | Direction | Verdict |
| --- | --- | ---: | :---: | :---: | --- |
| `age_curve_deviation` | market-value growth | **+0.0318** | 4/4 | 4/4 | PASS, **material** |
| `playing_time_growth` | compensation growth | +0.0074 | 3/5 | 5/5 | WEAK, immaterial |
| `trajectory_signal` | market-value growth | +0.0021 | 2/4 | 4/4 | WEAK, immaterial |

`trajectory_signal` and `playing_time_growth` are immaterial on every outcome,
mostly WEAK rather than PASS, and both go negative under the tree family — the
first reaching −0.016 on market-value growth. Improvement in production, and
growth in minutes, are not information about future appreciation that the price
and the age do not already hold.

`age_curve_deviation` is the strongest post-hoc signal found: **three times**
`comp_residual`'s increment against the same baseline, direction correct in every
fold on every outcome it passes, and — unlike the composites — needing no
previous season, so it is nearly free of the coverage hole. Two qualifications
that are not small: it does not survive the tree family (+0.0154, WEAK, negative
on two outcomes), and it fails materially on transfer fee given a sale, where
there is one scoreable fold.

### 3.2 The result I would keep if I could keep one

`age_curve_deviation` has the **largest nested increment** of the three and the
**worst backtest outcome** of any strategy in the project except buying the most
expensive players.

| Strategy | Nested increment | Backtest median log growth | 95% interval | Fell | Age |
| --- | ---: | ---: | :---: | ---: | ---: |
| `age_curve_deviation` | **+0.0318** | **−0.141** | [−0.347, +0.193] | 0.51 | 27.0 |
| `playing_time_growth` | +0.0043 | +0.244 | [−0.055, +0.461] | 0.36 | 26.0 |
| `trajectory_signal` | +0.0021 | +0.180 | [−0.048, +0.510] | 0.39 | 26.0 |
| `cheapest`, for scale | — | +0.876 | [+0.520, +1.114] | 0.18 | 22.7 |

Ranking on the ageing-curve deviation alone selects 27-year-olds who are
outperforming their curve, and **51% of that portfolio loses value.** The signal
adds information to a model that already holds price and age; it is a bad
ordering on its own, because what it selects for is not what a club is buying.

A 6b write-up that reported only increments would have called this the phase's
success. It is the phase's clearest illustration that a nested increment and a
portfolio outcome answer different questions — and Phase 6 said so first, on
weaker evidence.

### 3.3 Coverage — who these signals cannot see

| Signal | Coverage | Missing | Of which first-season | Mean age scored vs missing |
| --- | ---: | ---: | ---: | --- |
| `trajectory_signal` | 76% | 779 | **100%** | 27.9 vs 25.7 |
| `playing_time_growth` | 76% | 779 | **100%** | 27.9 vs 25.7 |
| `age_curve_deviation` | 82% | 583 | 28% | 27.3 vs 28.0 |

A trajectory signal cannot see the newest arrivals, who are 2.2 years younger
than the players it can see and are much of the group a recruitment tool exists
to find. That is the signal class on this data, not the implementation.

### 3.4 Part B — the growth target, and the expectation that held

| Target | R² | Naive baseline | **Margin** | Folds + | Target SD |
| --- | ---: | ---: | ---: | :---: | ---: |
| `level` | 0.7145 | 0.6077 | +0.1068 | 5/5 | 0.896 |
| `growth` | 0.4209 | 0.2092 | **+0.2116** | 5/5 | 0.629 |
| `growth_residual` | 0.2531 | **−0.0318** | **+0.2849** | 5/5 | 0.551 |
| `cohort_growth` | 0.3108 | 0.1487 | +0.1622 | 5/5 | 0.582 |

R² fell on every specification, as §19.2 recorded in advance that it would, and
the margin over the target's own naive baseline more than doubled.

**The fitted slope of T+2 compensation on T is 0.75–0.78, not 1**, stable across
all five folds — which is exactly why building both `growth` and
`growth_residual` was worth the effort. Fixing the slope at 1 leaves a systematic
function of the current salary inside the target and its baseline stays at 0.209;
fitting it removes that, and the baseline collapses to −0.032, worse than
predicting the mean. That collapse is the evidence, not the R².

### 3.5 Part C — the comparison

**Knowing a player's current salary explains 61% of his salary two years later
and none of his salary growth**, on the same players with the same features over
the same folds.

The level model beats that bar by **+0.107**. The growth-residual model beats it
by **+0.285**, while scoring less than half the R². The second is the better
model, and §19.2 was written before the run so that sentence could be made
without looking like a rescue.

**What it does not change.** The Phase 6 gate ran its backtest on market-value
growth and never on compensation, so nothing above touches it. The growth target
is a better specification, not a new capability, and a +0.285 margin on a target
with a 0.55 standard deviation is still modest. It is recommended for Phase 7
because it makes the reported number mean what a reader will assume it means.

---

## 4. Assumptions made

- **The ageing curve is a quadratic in age, per position.** Chosen in config
  before fitting, because §19.4 forbids expanding the model class and choosing a
  spline's flexibility from the results is that mistake one level down. A real
  ageing curve is not a parabola, and a better-specified curve might find more.
- **`ga_total_p90` is the response the curve is fitted to.** It is ASA's broadest
  single measure and it is thin for defenders, which §20.6 ranks as the largest
  data gap in the project.
- **The composites are equal-weighted rank means.** No weighting was fitted;
  fitting one on five folds is what §19.4 forbids.
- **The cohort is age band × position**, four bands by seven positions, with a
  30-row floor and the overall training median as fallback.
- **`price_and_age` uses age linearly.** The ageing-curve signal exists partly
  because that is a crude control, so the two are not independent tests of the
  same thing.

---

## 5. Unresolved issues and risks

1. **`age_curve_deviation` is family-sensitive.** PASS on four outcomes under the
   linear estimator, WEAK or FAIL under the tree. A signal that depends on the
   estimator is not established, and it is reported as not established.
2. **The three signals were tested on four folds, not five, in several cells** —
   the first-season gap thins the population below the minimum in the earliest
   fold. Comparisons against the Phase 6 signals' five folds are not exactly
   like for like, and the fold counts are printed in every row.
3. **The growth target has not been carried through the rest of the system.**
   The Opportunity Score, the backtest and the intervals all still run on the
   level target. Adopting it is a Phase 7 change with its own re-validation, not
   a relabelling.
4. **`cohort_growth` was expected to be the best specification and was not.**
   Stripping the age-and-position cohort median removes inflation but not the
   level effect, and the fitted-slope residual beats it. Reported as measured.
5. **AM players receive no ageing-curve signal in three of five folds**, so any
   Phase 7 use of it must state that a position is unscored rather than scored
   as zero.
6. **Nothing here was pre-registered.** §19 fixed the conditions and the
   expectation, but the choice of *which three signals* was made after seeing
   Phase 6's result. Three is a small enough number that the multiple-comparison
   risk is modest and it is not zero, and the strongest result surviving only one
   of two model families is consistent with a search that found noise.

---

## 6. Acceptance

| Condition | Status |
| --- | --- |
| Post-hoc labelling throughout | ✅ config, code, METHODOLOGY §19–20, report §5 |
| No pre-registered result replaced or recomputed | ✅ enforced in `track_1_verdict`, asserted by test |
| Same evaluation apparatus, age in baseline from the start | ✅ |
| Direction reported with every increment | ✅ |
| All three signals and all four targets reported | ✅ including the two that found nothing |
| No hyperparameter search or model-class expansion | ✅ Phase 5's grid, a fixed quadratic |
| Everything tried is in the write-up | ✅ §2 |
| "What data would change the answer" | ✅ METHODOLOGY §20.6, ranked by effect |
| Tests | ✅ **371 passing** |

---

## 7. What this exploration establishes

§19.5 recorded the reading in advance, and it is the one that applies:

**The Phase 6 finding survives a deliberate attempt to beat it.** Three further
§31 signal classes were tried with age controlled from the start. Two carry
nothing. The third is the strongest post-hoc result in the project, is three
times the pre-registered signal, does not survive a change of model family, and
ranks a portfolio worse than random selection would.

That is a stronger statement than Phase 6 alone could make. The conclusion is not
"we did not look hard enough" — it is that the signal in this data is weak,
direction-ambiguous and substantially age, and that a search designed to find
something better found one candidate whose own backtest disowns it.

The growth target is the phase's constructive output. It does not make the signal
larger; it makes the reported number honest, and it converts a headline of 0.715
into a defensible +0.285 over a bar that is genuinely naive.

---

**STOP.** Phase 6b is complete and awaits the gate decision before Phase 7.
