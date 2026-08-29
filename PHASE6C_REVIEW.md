# PHASE 6c REVIEW — Detection floor and coverage gap

Two additions before Phase 7, both post-hoc, both intended to strengthen the
negative finding rather than to search for a positive one.

**Neither did what was hoped, and both did what was asked.** Part 1 was meant to
answer the "you lacked power" objection with a number; the number concedes the
objection. Part 2 was meant to expose and partly close a coverage gap; it closed
one third of it and found that the closed third is where the signal is largest —
on too few folds to establish it.

---

## 1. What was completed

| Requirement | Where |
| --- | --- |
| MDE for the primary backtest comparison, assumptions and power level stated | `src/evaluation/power.py`, METHODOLOGY §21.1, report §6.1 |
| MDE for the nested-increment arm | §21.2, report §6.1 |
| Reported in reader units, not only as an effect size | log points, % of end-of-window value, and an illustrative portfolio figure with its arithmetic shown |
| The one sentence, adjacent to the negative finding | `EXECUTIVE_SUMMARY.md` §7 and `MODEL_CARD.md` intended-use — asserted by a test that reads both files |
| Every 6b signal reported on covered and uncovered populations | `src/evaluation/coverage.py`, §21.3, report §6.2 |
| A level-based variant built where coherent | `age_curve_deviation`, evaluated on the first-season stratum |
| Where not coherent, said so and built nothing | `trajectory_signal`, `playing_time_growth` — reasons recorded per signal in code and report |
| What remains uncovered, stated | §21.3 and `coverage_gap.json` |

**392 tests passing**, up from 371.

---

## 2. Part 1 — the detection floor

### 2.1 The result

Two-sided α = 0.05, power = 0.80, paired *t* on five season-level differences,
sd estimated from those same five on four degrees of freedom.

| Comparison | Observed | **Floor** | Floor's 95% interval | Floor ÷ observed | *p* |
| --- | ---: | ---: | :---: | ---: | ---: |
| model vs `cheapest` | +0.041 | **0.540** | [0.32, 1.55] | **13.3×** | 0.79 |
| Opportunity Score vs `cheapest` | −0.072 | 0.378 | [0.23, 1.09] | 5.3× | 0.52 |
| model vs `random` | +1.015 | 0.437 | [0.26, 1.25] | 0.43× | **0.001** |
| `age_curve_deviation` vs `cheapest` | −1.017 | 0.419 | [0.25, 1.20] | 0.41× | **0.001** |

**The sentence:** *given this design — five seasons, twenty-player portfolios,
and the observed season-to-season variance — an edge smaller than 0.54 log points
of market-value growth, a 72% difference in end-of-window value, would not have
been distinguishable from zero at 80% power.* Roughly €9.7m on a twenty-player
portfolio at the median selected value, as an illustration rather than a
valuation.

### 2.2 It lands against the evaluation, and is reported that way

The floor is **thirteen times** the effect in question. **This design can rule
out a large edge and cannot rule out a useful one.** The Phase 6 negative should
be read as *no large effect was detectable*, not *no effect exists*, and that is
a limitation of the evaluation rather than a property of the signal.

The design is not powerless, which is what makes the statement precise rather
than defeatist: it separates the model from random at *p* = 0.001, and separates
the ageing-curve ordering from the cheapest-players rule at *p* = 0.001 in the
other direction. It has power for large effects and none for the one at issue.

The honest limit of Part 1 itself: the floor's own 95% interval is [0.32, 1.55],
because five differences is a poor basis for estimating a standard deviation. The
floor is uncertain by nearly a factor of five, and reporting it as a point
estimate would have hidden that.

### 2.3 The finding I did not go looking for

**§17.1's materiality threshold of 0.01 sits below the detection floor for 12 of
16 nested comparisons.** The pre-registered rule is a sign test — a positive mean
and four of five folds positive — not a magnitude test, so it can award PASS to
an effect this design could not distinguish from zero. `comp_residual` on
market-value growth is the clean example: a §17.1 PASS at +0.0105, against its
own floor of 0.0293.

This criticises a criterion the project wrote and committed before seeing any
result. It does not invalidate the Phase 6 verdicts — they were applied exactly
as written, which is the point of writing them first — but three of the PASSes in
§1 of the report describe effects below their own floor, and the report now says
which.

Not fixed retrospectively. Rewriting §17.1 now, with the results visible, is the
thing this project's whole structure exists to prevent. Carried to Phase 7 as a
recommendation instead: pair any future fold-count rule with a magnitude floor
computed from the design.

---

## 3. Part 2 — the coverage gap

### 3.1 The uncovered population is the interesting one

| | First season | Every other season |
| --- | ---: | ---: |
| Rows in the scored folds | 535 (21.9%) | 1,907 |
| Mean age | 25.5 | 27.7 |
| Mean log market-value growth | **+0.101** | **−0.148** |
| Breakout rate | **0.281** | **0.160** |

The population the change-based signals cannot see **appreciates where the rest
declines and breaks out at nearly twice the rate**. The Phase 6b nulls for those
signals are verdicts about the other population, and both `EXECUTIVE_SUMMARY.md`
and `MODEL_CARD.md` now say so where a reader will meet them.

### 3.2 What was closed, and the result is not a null

`age_curve_deviation` is level-based, needs no lookback, and already reaches
**94.4%** of first-season rows — its coverage everywhere else is 94.2%.

| Stratum | Outcome | Increment | Folds | Direction | Floor |
| --- | --- | ---: | :---: | :---: | --- |
| first season | market-value growth | **+0.0674** | 2/2 | 2/2 | **not computable** |
| first season | breakout | **+0.0142** | 2/2 | 2/2 | **not computable** |
| not first season | market-value growth | +0.0231 | 4/4 | 4/4 | 0.0209 — cleared |
| not first season | breakout | +0.0030 | 3/4 | 4/4 | 0.0060 — not cleared |

**The signal is roughly three times larger on the population the other signals
cannot see.** Per the condition, that is reported as prominently as a null would
have been — it is in the report, in METHODOLOGY §21.3 and in the executive
summary.

**And it rests on two folds.** Splitting the population splits the folds; two is
below what a detection floor needs, so the larger estimate is **suggestive and
not established**. The smaller non-first-season increment clears its floor and
is. Part 1 was applied inside Part 2 rather than left in its own section,
precisely because a thin stratum with a large point estimate is the thing a
detection floor exists to catch — and without it this would have been written up
as 6c's success.

### 3.3 What was deliberately not built

No variant for `trajectory_signal` or `playing_time_growth`. Both are differences
across consecutive seasons and the change *is* the signal; a level substitute —
current production, a first-season minutes share — would be a different signal
under the same name, closing the gap in the write-up and not in the data. The
reason is recorded per signal in `VARIANT_COHERENCE`, printed in the report, and
asserted by a test.

---

## 4. Everything that was tried

Per the standing condition. Nothing was run that is not here.

- Paired MDE for four strategy comparisons; player-level unpaired MDE for the
  primary one, labelled an optimistic bound.
- Paired MDE for all 16 nested comparisons at the `price_and_age` baseline,
  linear family.
- Population contrast and per-signal coverage on both strata.
- Stratified nested tests for `age_curve_deviation` on three outcomes × two
  strata.
- **Considered and not done:** re-running the backtest at N = 10 and N = 40 to
  see whether a larger portfolio lowers the floor. It would have, mechanically,
  by averaging over more players — but the comparison would then be between
  designs rather than a property of the one reported, and §6c permits no new
  analyses beyond the two parts. Noted as a Phase 7 option.

---

## 5. Assumptions

- **α = 0.05, power = 0.80.** Conventional, and stated everywhere the number
  appears. A different power level moves the floor and the direction of the
  conclusion is not sensitive to it: at 50% power the floor is still an order of
  magnitude above the observed effect.
- **The paired test is the right one**, because both portfolios are drawn from
  the same population in the same season. An unpaired test would be wrong and
  would give a larger floor.
- **The season median is the unit.** The backtest's headline is a median log
  growth per season, so the floor is on that quantity. A mean-based design would
  have a different floor.
- **The reader-units translation holds every player at the portfolio's median
  market value** and nets off no acquisition cost, because none is observed. It
  is an illustration and is labelled one.

---

## 6. Unresolved issues and risks

1. **The floor is uncertain by a factor of five** ([0.32, 1.55]) because it rests
   on five differences. The conclusion survives the whole interval — even 0.32 is
   eight times the observed effect — but the number itself should not be quoted
   as precise.
2. **A high floor is not evidence of a real effect.** Nothing here says the model
   *does* have a useful edge; it says this evaluation could not have found one.
   Both errors are available to a careless reader and the wording in
   EXECUTIVE_SUMMARY and MODEL_CARD is chosen against the second.
3. **The first-season result is on two folds** and cannot be tested. It is the
   most promising thing in 6b and 6c combined and it is the least established.
4. **Three §17.1 PASS verdicts describe effects below their own floor.** Reported,
   not retracted.
5. **The gap is only one-third closed.** Two of three 6b signals remain blind to
   22% of the population, and closing that needs a player's record before he
   arrives in MLS — data this project does not have, which is where §20.6 already
   pointed.
6. **Splitting a population to expose a gap costs the power to measure it.**
   That tension is not resolvable at this panel size, and it is the reason Part 2
   ends in "suggestive" rather than in a verdict.

---

## 7. Acceptance

| Condition | Status |
| --- | --- |
| Both parts post-hoc, alongside Phase 6 and 6b | ✅ |
| MDE with assumptions and power level stated | ✅ never presented as a bare number |
| MDE for both arms | ✅ ordering and increment |
| Reader units | ✅ log points, % end value, illustrative portfolio figure |
| The sentence, adjacent to the negative finding | ✅ both documents, asserted by test |
| Reported honestly whichever way it landed | ✅ it landed against the evaluation |
| Every 6b signal on both populations | ✅ |
| Variant built where coherent, refused where not | ✅ one built, two refused with reasons |
| A better first-season result reported as prominently as a null | ✅ and qualified by its own fold count |
| No new signals, targets, or model families | ✅ |
| Everything tried is in the write-up | ✅ §4, including what was considered and not done |
| Tests | ✅ **392 passing** |

---

## 8. What Phase 6c changes about the project's conclusion

Before 6c the conclusion was: *a well-built system that beats chance comfortably
and has not been shown to beat a simple rule.*

After 6c it is more precise and less comfortable: *a well-built system that beats
chance comfortably, has not been shown to beat a simple rule, and could not have
shown it at this sample size unless the edge were enormous.* The evaluation
bounds the effect from above and not from below.

That is a weaker claim than the project had, and it is the true one. It also
sharpens what Phase 7 is for: a dashboard presenting a ranking whose edge over a
budget rule is unmeasurable at this n must say so on the page, not in a
methodology note — which is the same instruction the Phase 6 gate response gave
about weighting sensitivity, arriving now from a second direction.

---

**STOP.** Phase 6c is complete and awaits the gate decision before Phase 7.
