# PHASE 5 REVIEW — Modelling and Temporal Validation

**Gate question:** *"Does it beat the naive baseline out-of-sample, and are the
intervals calibrated?"*

**Yes to both, with one family of models failing the first and the classifier's
probabilities failing the second.** The detail is what matters here, and the
detail is below.

---

## 1. What was completed

### 1.1 The four pre-registered gate conditions

| Condition (METHODOLOGY §15) | Verdict |
| --- | --- |
| §15.1 — Track 1 must **beat** the naive previous-salary baseline | **Met by LightGBM only.** Ridge and elastic net fail |
| §15.2 — the Track 2 coverage confound, addressed before any trend claim | **Met.** No target has a material trend, so no trend is claimed |
| §15.3 — pooled by default, separate position models only where n supports it | **Met.** Pooled wins on every target; thresholds fixed in advance |
| §15.4 — intervals calibrated, and the calibration reported | **Met for regression.** The classifier's probabilities are not, and say so |

### 1.2 Phase 5 deliverables from the implementation plan

| DISCOVERY §12 item | Status |
| --- | --- |
| Baselines (previous value / previous salary / age + performance) | ✅ five, built before any model |
| Ridge / Elastic Net | ✅ and both fail the Track 1 bar |
| GBDTs | ✅ LightGBM, best on all three targets |
| Rolling-origin validation | ✅ five expanding-window folds, 2019–2023 |
| Multicollinearity diagnostics (§19) | ✅ VIF, pairs, and coefficient instability measured |
| Ablation (§33) | ✅ by feature group, loss and alone |
| Position-model comparison | ✅ threshold fixed in advance, reported either way |
| Uncertainty, conformal/quantile, with calibration checks | ✅ split + normalised conformal, isotonic for the classifier |

---

## 2. Files created and modified

| File | Purpose |
| --- | --- |
| `src/models/design.py` | **New.** Which safe columns get modelled, and how they are prepared |
| `src/models/validation.py` | **New.** Rolling origin, metrics, the coverage-confound tests |
| `src/models/baselines.py` | **New.** The five bars |
| `src/models/zoo.py` | **New.** Ridge / elastic net / logistic / LightGBM |
| `src/models/train.py` | **New.** Orchestration, conformal intervals, recalibration |
| `src/models/uncertainty.py` | **New.** Conformal widths, coverage, Brier decomposition |
| `src/models/diagnostics.py` | **New.** §19, §33, position comparison |
| `src/models/report.py` | **New.** `reports/model_performance.md` |
| `src/utils/jsonio.py` | **New.** The encoder fix — see §5.1 |
| `tests/test_models.py` | **New.** 32 tests |
| `src/features/build_model_frame.py` | Collinearity scan widened to carried columns |
| `tests/test_model_frame.py` | Duplicate rules split in two |
| 15 modules across `src/` | Migrated off `json.dumps(default=str)` |
| `METHODOLOGY.md` | §16 — results; §15 unchanged, because it was written first |
| `README.md` · `MODEL_CARD.md` · `EXECUTIVE_SUMMARY.md` | Phase 5 status and results |

---

## 3. Tests run

**281 passing**, up from 248 at the Phase 4 gate.

The new tests target the machinery rather than the metrics, because a wrong R²
is visible and a wrong fold is not:

- **A fold's training seasons always precede its test season**, and the window
  expands rather than slides.
- **A persistence baseline predicts every test row**, including rows where the
  earlier value is missing. Scoring it only where it happens to be available
  would let the baseline pick its own test set and flatter it.
- **The imputation median comes from the training fold only** — asserted on a
  fixture where the two medians differ.
- **A one-hot level present in test but not train does not misalign the
  columns.**
- **`np.False_` survives a JSON round trip as `False`** — see §5.1.

ASA-only tier re-verified end to end: Track 1 delivers a complete result
(LightGBM 0.696, beats the bar 5/5 at +0.088, intervals calibrated), and the
Track 2 targets now report *why* they are absent rather than blaming a fold
shortage.

---

## 4. Results

### 4.1 Track 1 — the pre-registered gate condition

The bar is a univariate regression of the target on the compensation known at
the prediction date, fitted per fold. DISCOVERY §8.2 predicted it would be
strong. It is.

| Model | R² mean | Range | vs bar | Beats bar |
| --- | ---: | --- | ---: | :---: |
| **LightGBM** | **0.715** | 0.686–0.755 | **+0.107** | **5/5 ✅** |
| `salary_at_prediction_date_fitted` — *the bar* | 0.608 | 0.566–0.683 | — | — |
| Elastic net | 0.588 | 0.531–0.651 | −0.019 | 2/5 ❌ |
| Ridge | 0.579 | 0.478–0.664 | −0.029 | 2/5 ❌ |
| `salary_at_prediction_date_carried` | 0.387 | 0.319–0.506 | −0.221 | 0/5 |
| `age_and_performance` | 0.014 | −0.476–0.308 | −0.594 | 0/5 |

**An 83-feature regularised linear model is worth slightly less than one
variable on this target.** That is the finding, and it is reported as a failure
of those families rather than averaged away.

**The margin against the stated reference.** §15.1 named **0.087** — what salary
adds over performance on the market-value target — as the reference point.
LightGBM's entire margin over the naive baseline is **+0.107**: the same order
of magnitude. The model adds real information beyond the player's current price,
and the amount is comparable to the quantity Phase 3 identified as largely
mechanical. It is not a large margin and is not described as one.

### 4.2 The baseline was rebuilt because the first one was a straw man

The first implementation predicted the target by carrying the earlier log salary
forward unchanged and scored **R² = −0.40** — worse than predicting the mean,
because MLS compensation inflates and a carried value is systematically low two
seasons on. Every model beat it comfortably, and beating it would have proved
nothing.

The bar is now a *fitted* univariate regression, which gets an intercept and a
slope and therefore asks the question worth asking: does knowing everything else
about the player beat knowing his current price? Both forms are in the results
table so the difference between the weak and strong readings of "the naive
baseline" is visible rather than assumed.

### 4.3 Track 2 and the classifier

| Target | Bar | Best | Margin | Folds |
| --- | ---: | ---: | ---: | :---: |
| Market value T+2 (R²) | 0.361 | **0.638** | +0.277 | 5/5 ✅ |
| Any fee-bearing sale (AUC) | 0.702 | **0.775** | +0.074 | 5/5 ✅ |

Track 2's bar is far weaker than Track 1's — 0.361 against 0.608 — because a
valuation is less persistent than a salary. Two years on, what a player is
*worth* has moved much more than what he is *paid*. That asymmetry is the reason
the dual-track design earns its keep.

**`age_and_performance` — a small ridge with no monetary feature at all —
scores 0.364 on Track 2, matching the current-valuation baseline.** Age and
performance alone predict future market value about as well as today's price
does.

### 4.4 The gate's other half: are the intervals calibrated?

Split conformal, calibrated on a held-out training season per fold. The
guarantee holds under exchangeability; a temporal panel is not exchangeable, so
the empirical coverage is the result and the nominal level is only the claim.

| Track | Nominal | Empirical | Folds on target | Median width | Verdict |
| --- | ---: | ---: | :---: | ---: | :---: |
| Track 1 | 80% | 78.4% | 5/5 | ×3.1 | **calibrated** |
| Track 1 | 90% | 89.7% | 5/5 | ×4.6 | **calibrated** |
| Track 2 | 80% | 77.9% | 4/5 | ×4.8 | **calibrated** |
| Track 2 | 90% | 88.4% | 4/5 | ×8.7 | **calibrated** |

**Calibrated and enormous.** A 90% Track 1 interval spans a factor of 4.6: for a
$500k player, roughly $235k to $1.1m. The interval is honest and it is not
precise, and any scouting output that quotes it has to say both.

**The classifier fails this half.** AUC 0.775 says the ordering is good; a Brier
skill of **+0.041** over the base rate and calibration gaps to **18 points** say
the numbers attached to that ordering are not probabilities. Isotonic
recalibration on a held-out training season lifts skill to +0.084 and cuts the
gap to 0.159, and being monotone it leaves the ranking and the AUC untouched. It
improves four folds and worsens the earliest and smallest. **The output is a
ranking, not a probability**, and the model card says so.

### 4.5 The Phase 4 blocker, resolved

METHODOLOGY §15.2 made the coverage confound a blocker. Three things came out of
working it:

**First, the confound was smaller than the Phase 4 review implied.** Track 2's
label coverage spans 23%–67% across the *panel*, but only **54%–67% across the
scored test folds** — the thin early seasons are only ever training data, since
the first scored fold is 2019. Quoting the panel range as the range validation
is exposed to overstates it, and the report now prints both.

**Second, there is no material trend on any target.**

| Target | Trend/season | Coverage-matched | Implied total | Material? |
| --- | ---: | ---: | ---: | :---: |
| Track 1 | +0.0019 | +0.0022 | +0.008 | no |
| Track 2 | −0.0094 | +0.0025 | −0.038 | no |
| Classifier | −0.0027 | −0.0064 | −0.011 | no |

Every implied movement is below 0.05 across the whole panel. So the honest answer
to the blocker is that **there is no trend for the confound to contaminate, and
none is claimed** — not that the confound was ruled out. Track 2's movement
additionally reverses sign under coverage matching, which is a second reason not
to read it.

**Third — and this is the part that would have mattered — the labelled
population's composition is not stable.** Requirement 3 asked whether rising
coverage adds more of the same players or different ones. Standardised mean
difference, labelled minus unlabelled, on Track 2:

| Covariate | 2015 | 2023 | Range | Sign stable |
| --- | ---: | ---: | ---: | :---: |
| `guaranteed_compensation` | +0.379 | −0.055 | 0.453 | **no — flips** |
| `age_at_league_year_end` | −0.488 | −0.772 | 0.339 | yes |
| `minutes_played` | +0.177 | +0.572 | 0.394 | yes |

**Transfermarkt's coverage changed character, not just size.** In 2015 it
tracked the better-paid players; by 2023 the labelled set is no better paid than
the unlabelled and is markedly younger and higher-minute. Coverage-matched
thinning fixes a size difference and cannot fix this. It does not invalidate the
present results — there is no trend resting on it — but any Phase 6 backtest
that compares *eras* is exposed to it, and §7 carries that forward.

### 4.6 What the models actually use

Ablation by feature group. *Loss* is what removing the group costs.

| Group removed | Track 1 | Track 2 | Classifier |
| --- | ---: | ---: | ---: |
| `monetary` | **0.266** | 0.085 | 0.009 |
| `age` | 0.013 | **0.113** | 0.022 |
| `transfermarkt_presence` | — | 0.023 | **0.047** |
| everything else | ≤0.006 | ≤0.016 | ≤0.007 |

**Three targets, three different problems.**

- Track 1 is compensation predicting compensation. The monetary block *alone*
  scores 0.670 against a full model of 0.715 — 94% of the model from one family,
  and everything else in the matrix is worth about 0.045 between them.
- **Track 2 is led by age, ahead of money.** This is the most encouraging result
  in the phase: age is not a price, so a model leaning on it is not simply
  reading the market back to itself.
- The classifier is led by Transfermarkt presence and prior transfer history —
  partly a statement about *who gets tracked* rather than who gets sold, and
  flagged as such rather than presented as a scouting insight.

### 4.7 Position models (brief §23)

Threshold fixed at 400 rows in advance, in code, before any result.

| Target | Tested separately | Separate wins | Not tested |
| --- | --- | --- | --- |
| Track 1 | CB 528, FB 528, W 479 | 0/5, 0/5, 0/5 | DM 334, ST 330, CM 266, AM 123 |
| Track 2 | CB 409 | 0/5 | W 392, FB 346, ST 234, DM 219, CM 205, AM 125 |
| Classifier | CB 552, W 474, FB 435 | 1/5, 0/5, 2/4 | ST 347, DM 285, CM 265, AM 160 |

**Pooled wins on every target and position on average**, by 0.03–0.13. Brief §23
asks for the comparison to be made empirically and warns against assuming
position-specific models are better; it was, and they are not. Attacking
midfield — 123 to 160 rows — could not have supported a separate model on any
reading, and is listed rather than omitted.

Goalkeepers remain separate on the §13 rationale — disjoint feature sets — not
on sample size, and would at any n.

---

## 5. Faults found in this phase's own work, and in earlier phases

### 5.1 A JSON encoder that inverted a conclusion

`json.dumps(default=str)` turned `np.False_` into the **string** `"False"`,
which is truthy. The Track 2 coverage-confound check had **failed**, and the
report rendered it as passed. No exception, no warning, a plausible document.
The failure can only go one way, because there is no falsy string.

Fixed as a class rather than an instance: `src/utils/jsonio.py`, all 15 call
sites migrated, and the whole pipeline re-run. Writing its tests found two more
faults in the fix — `numpy.float64` **is** a `float` subclass so `default` never
fires for it, while `numpy.bool_` is **not** a `bool` subclass so it does; and
`ndarray.tolist()` already yields Python scalars, so recursing rejected its own
output.

### 5.2 A season index in the design matrix

`salary_season` correlates with `season` at 1.000. `season` had been excluded on
the grounds that a model given a season number will extrapolate a time trend it
cannot validate — and leaving `salary_season` in was that rule with a hole in
it. Under rolling-origin validation the hole is not harmless: every test row
lies beyond the range any split was learned on.

### 5.3 Exact duplicates that Phase 4's scan could not see

`age_at_prediction_date` ~ `age_at_league_year_end` and `n_teams` ~
`multi_club_season` both correlate at 1.000 and both reached the design matrix,
producing a variance inflation factor of **1.5 × 10¹⁵** — a singular correlation
matrix. Phase 4's pre-scan missed them because it compared only the columns *it
created* and never compared those with the ones carried forward from the panel.

The panel may legitimately carry both age conventions — the U22 rule needs the
League Year one. So the rule is not "never two identical columns" but **"never
two identical columns in a model"**, and the tests now say that in two parts.

**Removing all of §5.2 and §5.3 changed the results very little** — LightGBM
0.7135 → 0.7145, 0.6410 → 0.6382, 0.7724 → 0.7754 — which is the point of
checking rather than assuming. The linear models lost ground, which is what
should happen when a penalty can no longer split weight across two copies of age.

### 5.4 The straw-man baseline

Covered in §4.2. Caught before it was reported, but it was written first.

---

## 6. Assumptions made

- **A hyperparameter grid of three alphas and two depths.** DISCOVERY §9.4 asked
  for a small space and strong regularisation priors; this is small enough that
  a better configuration may exist outside it, and that is the trade accepted.
- **The inner selection split is the last training season.** A random inner
  split would let the search see seasons after the ones it validates on.
- **Difficulty for normalised conformal is the model's own predicted absolute
  error**, fitted on proper-training rows. Its in-sample optimism makes those
  intervals slightly narrow, which the empirical coverage check would catch and
  did not.
- **Coverage-matched thinning keeps the highest-minutes rows**, as a stand-in
  for the earlier era's selection. An approximation, labelled as one; it cannot
  recover the actual 2015 selection rule.
- **A materiality threshold of 0.05 of R²/AUC across the panel.** Set in code,
  and it is a judgement rather than a test.
- **LightGBM with 400 trees at depth ≤15 leaves is "the GBDT".** CatBoost and
  XGBoost are installed and were not run; the comparison is not made.

---

## 7. Unresolved issues and risks

1. **The labelled population's composition drifts (§4.5).** No present result
   rests on it, but a Phase 6 backtest that compares eras — "would this have
   worked in 2017?" — is directly exposed. Any such comparison must be run on a
   composition-matched population or reported as era-specific.
2. **68–72% of the average test fold is a player the training folds have already
   seen** (Track 1 69–76% across folds; Track 2 68%, classifier 69% on average).
   Legitimate temporally, but it correlates errors within a
   player, so every fold's standard error is optimistic and the fold-to-fold sd
   understates real uncertainty. Not corrected: dropping repeat players would
   discard the panel structure.
3. **Track 1 is 94% one feature family.** A compensation model that is mostly
   compensation is honest but has limited scouting value on its own. Phase 6's
   undervaluation signal is where the residual has to earn its keep — and the
   residual is what is left after the price is removed, which is a much smaller
   quantity than R² = 0.715 suggests.
4. **The classifier's probabilities are not usable as probabilities**, before or
   after recalibration in the earliest fold. Any Opportunity Score component
   built on it must use the rank.
5. **Intervals are calibrated and span a factor of 4.6.** A recommendation
   quoting a point estimate without the interval would misrepresent the model by
   a wide margin, and the dashboard has to make that hard to do.
6. **Track 2's T+3 horizon was not modelled.** Three cohorts; the T+2-as-primary
   recommendation from Phase 2 stands and T+3 remains unmodelled rather than
   modelled badly.
7. **No model comparison beyond LightGBM among GBDTs**, and no calibration of
   the regression models' point predictions by position — a model can be
   calibrated overall and biased for centre-backs.
8. **`age` leads Track 2's ablation**, which is encouraging, but age is also the
   feature most likely to be doing work that a market-value *valuer* does
   explicitly. The circularity in §10.2 is not fully separable here.

---

## 8. Acceptance criteria

| Criterion | Status |
| --- | --- |
| Baselines built before models, and beaten rather than reported alongside | ✅ met by LightGBM; linear families fail and are shown failing |
| Ridge / Elastic Net / GBDT all fitted and compared | ✅ |
| Rolling-origin temporal validation | ✅ five folds, expanding window |
| Per-fold results, never only a mean | ✅ with label coverage in the same row |
| Coverage confound addressed before any trend claim | ✅ no material trend; none claimed |
| Composition checked, not just size | ✅ drift found and carried forward |
| Multicollinearity diagnostics (§19) | ✅ VIF, pairs, coefficient sign flip measured |
| Ablation (§33) | ✅ loss and alone, by group |
| Position comparison, threshold set in advance | ✅ reported for positions that lost too |
| Uncertainty with calibration checks (§27) | ✅ calibrated for regression; classifier's failure reported |
| ASA-only tier still runs end to end | ✅ complete Track 1 result |
| Tests | ✅ **281 passing** |

**Phase 5 meets its acceptance criteria.**

---

## 9. Gate question: *"Does it beat the naive baseline out-of-sample, and are the intervals calibrated?"*

**Data engineer.** Yes, and the part I would point at is that the phase found
two faults in the layer beneath it — a season index and a singular correlation
matrix — and that removing them moved the headline by 0.001. That is the useful
kind of null result: it says the earlier numbers were not resting on the
mistakes. The encoder bug is the one I would want remembered, because it is the
only fault here that produced a *wrong document* rather than a wrong number, and
it was found by reading output rather than by any test.

**Data scientist.** Yes to both halves, with the important qualifications
stated. The result I would defend is that the pre-registered bar did its job:
two of three model families failed it and are reported as failing, which would
not have happened if the bar had been chosen after seeing the results. The
result I would want challenged is Track 1's +0.107 — the model is 94% monetary
features, and R² = 0.715 on a target that persistent flatters the impression of
what has been learned. The honest headline for Track 1 is the margin, not the
level.

**MLS sporting director.** The market-value model is the one I would use, and
for a reason the table doesn't shout: age and performance beat today's price at
predicting the price in two years. That is the arbitrage claim, stated as a
measurement. What I would not accept is a number without its interval — a factor
of 4.6 on a $500k player is $235k to $1.1m, which changes whether I make the
call. And I would want the sale probability treated as an ordering, since the
review says plainly it is not a probability.

**Hiring manager.** The thing that reads well is that the phase reports its own
failures at the same volume as its successes: a straw-man baseline caught and
replaced, a linear model that lost, a classifier that ranks but cannot be
believed as a probability, and a bug that had already inverted a conclusion in a
generated document. The thing I would push on is §7.3 — a compensation model
that is nine-tenths compensation needs Phase 6 to show the residual carries
signal, and if it does not, the honest conclusion is that Track 1 is a control
rather than a product.

---

## 10. What should be changed before proceeding

1. **Phase 6's backtest must not compare eras without composition-matching**
   (§4.5). The drift is documented; using it would be a choice.
2. **Report the undervaluation signal against the residual, not the level.**
   Track 1's R² is mostly price predicting price; the signal lives in what is
   left.
3. **Use the classifier's rank, never its probability**, in any Opportunity
   Score component.
4. **Carry the interval into every published recommendation.** A point estimate
   alone misrepresents this model by a factor of four.
5. **Treat the fold-to-fold sd as a lower bound** on uncertainty, given the 72%
   repeated-player share.

---

**STOP.** Phase 5 is complete and awaits the gate decision.
