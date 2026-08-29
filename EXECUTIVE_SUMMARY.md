# EXECUTIVE_SUMMARY.md

**MLS Player Arbitrage — executive summary**

> **Status: Phase 6c of 7 complete.** Every figure here is reproducible from
> committed code and out-of-sample. Nothing is illustrative, and no result
> appears before the pipeline has produced it.

---

## 0. The result

This project set out to find undervalued MLS players. What it can defend is a
measurement of what it could and could not have found.

The apparatus is sound. Point-in-time panel, audited leakage boundary,
rolling-origin validation, gate conditions written before each phase ran,
calibrated intervals, and a backtest against every naive alternative the brief
names. Against random selection the shortlist wins decisively: **+0.917** median
log market-value growth against **−0.098**, at *p* = 0.001.

Against the alternative that matters it returns **+0.917 to +0.876**, and a power
calculation shows that comparison could never have settled anything. **An edge
smaller than 0.54 log points, a 72% difference in end-of-window value, would not
have been distinguishable from zero at 80% power.** The observed edge is thirteen
times below that floor.

So the conclusion is not that no undervaluation signal exists. It is that **this
design could not have detected one of useful size, while having ample power for a
large one.** It bounds the effect from above and says nothing about the floor.

That is a weaker claim than the project set out to make. It is the true one, and
every section below is written to it.

---

## 1. The business problem

Can we identify MLS players who are currently potentially undervalued and are
likely to increase substantially in value, or to generate a high-value transfer,
within the next two to three years?

The deliverable is not a price. It is an answer to **"which players should this
club investigate further, and why?"** — a shortlist a sporting director can act
on, with the reasoning, the uncertainty and the blind spots attached.

---

## 2. Data assembled

| Layer | Source | Coverage | Role |
| --- | --- | --- | --- |
| Performance | American Soccer Analysis API | MLS 2013–2026, ~100% | Spine |
| Compensation | MLSPA, served through ASA under the same player ID | 2013–2026, ~100% | Spine |
| Market value | Transfermarkt CC0 redistribution | usable from ~2021 | Optional overlay |
| Transfers | Transfermarkt CC0 redistribution | 1,578 MLS outbound moves since 2015, 369 with a fee | Optional overlay |

**The single most consequential design decision** is that these are two tiers,
not one dataset. The market-value overlay is isolated behind a configuration
flag, and the pipeline runs end-to-end and produces a complete deliverable with
it disabled, verified rather than asserted. That is a licensing hedge, a
property, and a discipline: it forces the undervaluation work to stand on
observable performance and compensation rather than leaning on a market value it
is trying to beat.

**Verification, not assumption.** ASA's compensation figures were checked
against the MLSPA's own published guides across 1,687 player records:
**100% agreement** on both base salary and guaranteed compensation.

---

## 3. Historical coverage

Panel: **7,495 player-seasons, 2,534 players, 2015–2025**; 5,515 rows meet the
≥500-minute inclusion threshold. Compensation coverage is 99.9%. Market-value
coverage at the prediction date runs 28% in 2015 to 92% in 2025.

The modelling window differs by track, because the data does:

| Track | Target | Feature years | Cohorts at T+2 | Coverage |
| --- | --- | --- | ---: | --- |
| **1 — compensation** | future guaranteed compensation | 2015–2023 | 9 | ~100% |
| **2 — market value** | future market value, fee-bearing sale | 2021–2024 | 4 | ≥70% |

---

## 4. Methodology

Full detail in [METHODOLOGY.md](METHODOLOGY.md). Four decisions do most of the
work.

**A prediction date that was validated, not assumed.** Every observation is
stamped **1 February of T+1** and every value in the row was knowable then.
Phase 1 proposed that date; Phase 3 tested it against four independent
calendars. The MLSPA release calendar holds in all eleven seasons. The
Transfermarkt batch calendar holds from 2016 and **fails in 2015**, where the
most recent valuation is a median 337 days old — recorded as a per-season
deviation rather than averaged away. And the date lands at or immediately before
the opening of the MLS Primary Transfer Window in every sourced season, which is
what makes it a *recruitment decision point* rather than an arbitrary cutoff.

**Dates that are not events are treated as intervals.** Transfermarkt rounds a
large share of transfers to a window boundary. `01-01` *opens* a window that
stayed open into late April or later every season, so it is **not** knowable on
1 February; `12-31` *closes* a calendar year, and MLS contracts run to that
date, so it **is**. The data corroborates the split: 0 of 145 MLS outbound moves
stamped `12-31` carry a fee, against 32 of 114 stamped `01-01`. Events whose
interval straddles the prediction date are counted, excluded from both sides,
and reported — never guessed at.

**Leakage is prevented structurally.** Salary is stored at
`player × season × release` grain and market value at `player × valuation_date`
grain, so "the 2023 value" is not a quantity anyone can accidentally use.
[LEAKAGE_AUDIT.md](LEAKAGE_AUDIT.md) and
[DATA_DICTIONARY.md](DATA_DICTIONARY.md) are *generated* from a registry that
lives beside the code, and a panel column with no leakage declaration fails the
build.

**Estimates are labelled as estimates.** Historical roster designation does not
exist as data. The two proxies built from what does exist carry a mandatory
`_estimated` suffix and a measured accuracy — including the inconvenient half:
`comp_above_max_budget_charge_estimated` recovers 100% of 20 hand-checked Designated Players
but flags more than three players at 85% of club-seasons, so it is a
compensation tier and **not** a DP proxy.

---

## 5. Best-performing model

**LightGBM, on all three targets, out-of-sample across five rolling-origin
folds.** Gradient boosting beats both regularised linear families everywhere,
and on the compensation track it is the *only* family that clears the
pre-registered bar.

| Target | Naive bar | LightGBM | **Margin — the headline** | Folds beaten |
| --- | ---: | ---: | ---: | --- |
| Compensation at T+2 (R²) | 0.608 | 0.715 | **+0.107** | 5/5 |
| Market value at T+2 (R²) | 0.361 | 0.638 | **+0.277** | 5/5 |
| Any fee-bearing sale (AUC) | 0.702 | 0.775 | **+0.074** | 5/5 |

**The margin is the result; the level is not, and on Track 1 the level is close
to uninformative.** Compensation at T+2 is a mechanically persistent target —
contracts, raises and options tie it to the salary already known — and 94% of
the Track 1 model comes from one feature family, which scores 0.670 on its own
against a full-model 0.715. Knowing only the player's current price already
reaches 0.608. So an R² of 0.715 is not evidence that the model understands
players; **+0.107** is what it adds beyond the price, and it is that figure this
document defends. It is not a large margin and is not described as one.

Ridge and elastic net score 0.579 and 0.588 on compensation, against a bar of
0.608 — an 83-feature linear model worth slightly LESS than one variable. That
is the result DISCOVERY §8.2 predicted before any model existed, and it is
reported as a failure of those families rather than smoothed into an average.

## 6. Temporal validation results

Five expanding-window folds, 2019–2023. **No target shows a material trend
across folds** — the largest implied movement over the panel is 0.038 of R²,
below the 0.05 threshold at which a slope is worth the word. The Phase 4 gate
blocked on a coverage confound that would have made a fold trend
uninterpretable; the answer is that there is no trend for it to contaminate, and
none is claimed.

Track 2's fold-to-fold movement additionally reverses sign once folds are
matched on label coverage (−0.0094 → +0.0025 per season), which is a second
reason not to read anything into it.

**Interval calibration.** Track 1 covers 78.4% at a nominal 80% and 89.7% at
90%, on 5 of 5 folds. Track 2 covers 77.9% and 88.4%, on 4 of 5. Both are
calibrated. Both are wide: a 90% Track 1 interval spans a factor of 4.6 —
$235k to $1.1m on a $500k player, which is calibrated and nearly unusable for a
recruitment decision. That is a finding, not a footnote.

Fold-level results are reported individually in
`reports/model_performance.md`, with label coverage in the same row as every
metric. A mean across five folds is a summary of five numbers, and the five
numbers are the finding.

## 7. Key findings

**The one-line summary, stated rather than left to a reader to infer: this is a
well-built system that beats chance comfortably and has not been shown to beat a
simple rule.** Against random selection the twenty-player shortlist is worth
+0.917 median log market-value growth to −0.098. Against picking the cheapest
available players it is worth +0.917 to +0.876, with overlapping bootstrap
intervals.

The two are not even measured on the same population. Outcome coverage is 99% for
the model's picks and 63% for the cheap rule's, and §10.3 established that
missingness here correlates with exit from the league. So the cheap portfolio's
missing 37% is unlikely to be missing at random, and in a direction that matters.
Whether that understates or overstates the gap between the two strategies cannot
be determined from this data. Everything below should be read against that.

**How small an edge this design could have seen.** Given five seasons,
twenty-player portfolios and the observed season-to-season variance, **an edge
smaller than 0.54 log points of market-value growth would not have been
distinguishable from zero** at 80% power. That is a 72% difference in
end-of-window value. Two-sided α = 0.05, paired across seasons. The floor's own
95% interval runs 0.32 to 1.55, because its standard deviation rests on four
degrees of freedom.

The observed edge over the cheapest-players rule is **+0.041**. The floor is
**thirteen times** that. **This evaluation can rule out a large edge and cannot
rule out a useful one**, so the negative finding above means *no large effect was
detectable*, not *no effect exists*. The distinction is a property of the
evaluation design rather than of the signal.

The design is not powerless. It separates the model from random selection at
p = 0.001 and separates the ageing-curve ordering from the cheap rule at
p = 0.001 in the other direction. It has power for large effects and none for the
one at issue.


**1. Ranking on current performance destroys value.** Every performance-ranked
baseline in the backtest is negative — highest on-ball value added −0.166,
highest goals per 90 −0.300 — and ranking on current market value is **−0.533**
with 76% of the portfolio falling over two years. The best current performers are
older and already priced. This is the arbitrage premise stated as its
contrapositive, and it is the finding here that survives the most scrutiny.

**2. Age and performance predict future market value about as well as today's
price does.** A small ridge with no monetary feature scores 0.364 on
market value at T+2, against the current-valuation baseline's 0.361. Age leads
Track 2's ablation ahead of money.

**3. Salary carries information a third-party valuation does not.** The
compensation residual — what a player is paid, minus what his performance implies
he should be paid — predicts subsequent appreciation, sale and breakout. The
market-value residual fails on every outcome. A Transfermarkt valuation is
already partly a model of age and performance, so its residual has been spent
before this project sees it; a salary is set by a bargaining process carrying
reputation, negotiation and roster mechanics as well.

**4. Two of three model families fail the compensation bar, and are reported
failing it.** An 83-feature regularised linear model is worth slightly less than
one variable on that target.

**5. Calibrated intervals are nearly unusable for a single decision.** A 90%
compensation interval spans a factor of 4.6 — $235k to $1.1m on a $500k player.
Honest and imprecise, and both halves are the finding.

## 8. Potential undervaluation findings

**The signal is real, smaller than it first appears, and initially points the
wrong way.**

**It clears the pre-registered bar.** Against a baseline that already knows both
of a player's prices, the model's predicted market-value growth adds **+0.220 R²**
on subsequent growth and **+0.082 AUC** on breakout, in 5 of 5 folds. Track 1's
model margin adds +0.077 R² on compensation growth, direction correct in every
fold.

**Its direction inverts the story it was built to tell.** The compensation
residual passes on market-value growth (+0.031, 5/5) with its coefficient
*positive* in 5 of 5 folds: players paid **more** than their performance implies
are the ones who appreciate. An increment in R² is direction-agnostic, so this
would have read as a success in any table showing only the increment.

The mechanism is age, diagnosed after the fact and labelled as such. MLS pays
veterans more, so a young player's performance-implied compensation is low and
his residual is high — and young players appreciate. With age in the baseline the
increment falls from **+0.031 to +0.011** and the direction corrects in 5 of 5
folds. Roughly two-thirds of the apparent undervaluation signal was age; a real
and much smaller one survives underneath.

**At the shortlist level it is not distinguishable from picking cheap players.**
Twenty slots per season, 2019–2023: the model's ordering returns a median log
market-value growth of **+0.917**, the cheapest-players rule **+0.876**, random
**−0.098**. The bootstrap intervals for the first two overlap heavily, and the
cheap rule's outcome is measured on only 63% of its picks against the model's
99% — they are not scored on the same population. The model beats chance
comfortably; it does not demonstrably beat a naive budget rule at this sample
size, and no claim is made that it does.

**The Opportunity Score is an ordering, not an expectation.** Brief §30's
`P(breakout) × projected value − cost` was built and backtested rather than
dismissed; it finishes at +0.271 against the rank composite's +0.805, and its two
defects were named in advance — the probability is not calibrated and the
acquisition cost is not observed. Three further things about the score are
reported because they are true rather than because they help: it loses to its own
best component (+0.805 against +0.917 for predicted growth alone), its largest
component correlates 0.64 with simply picking cheap players, and it can only
score 59–80% of the population, the unscoreable being systematically cheaper.

**A fifth of the population cannot be ranked at all, and it is the cheaper
fifth.** In the most recent season the board covers 449 of 559 players. The other
110 have no external market valuation. Three of the score's five components need
one, so those players are absent from the ranking rather than placed at the
bottom of it. Mean compensation among them is $532k against $808k for the players
the board can rank.

This is §10.3's survivorship finding arriving in the product. Transfermarkt
tracks players who become prominent, so a tool built to find undervalued players
is blind to a fifth of the market, skewed toward the cheap end. That is a scope
limit on every ranking the system produces rather than a caveat about any one of
them, which is why it sits on the board above the table.

**A quarter of the population is invisible to the trajectory signals, and it is
the quarter that matters.** Players in their first observed MLS season are 22% of
the scored population and cannot be scored at all by the two change-based Phase
6b signals — there is no previous season to difference against. That group
appreciates where the rest of the population declines (**+0.101 against −0.148**
mean log market-value growth) and breaks out at **28% against 16%**. The null
verdicts for those signals are therefore verdicts about the *other* population,
and are stated that way. The one level-based signal, deviation from a
position-specific ageing curve, does reach 94% of them — and is roughly three
times larger there than elsewhere, on two scoreable folds, which is suggestive
and not established.

**The ASA-only fallback runs and is close to worthless.** With the Transfermarkt
overlay disabled — the tier Phase 1 required to produce a complete deliverable on
its own — the reduced ordering returns **+0.104** median log market-value growth
against +0.876 for picking the cheapest players, and its top-20 overlaps the full
score's by 0.10. Every artefact is produced; the recommendations are not ones
this project would stand behind. Every phase so far has verified that the tier
*runs*; this is the first that can say what it is worth.

Re-weighting it to win would be fitting the only test set the project has.
Selecting the weighting prospectively from finished seasons returns +0.786
against the fixed default's +0.805 and a hindsight bound of +1.008 — the
formulations are not distinguishable on five seasons of evidence.

## 9. Salary findings

*Pending — Phase 5.* The framing is fixed in advance; see §12 below.

## 10. Backtest results and example recommendations

*Pending — Phase 6.*

---

## 11. What has been found so far

These are Phase 1–4 findings about the *data*, and several of them changed the
project's scope.

**Market value is the binding constraint, not performance.** Performance and
compensation are complete from 2013 under one stable player ID. Market value is
not. That inverted the expected shape of the project: the statistically deep
track is compensation progression, and market value is a shallower, openly
caveated overlay.

**The €5m transfer target is not powered, and will not be modelled.** This was
pre-registered as a risk before any model existed and checked before the
threshold was chosen. Across rolling-origin folds, the smallest test fold at a
€5m threshold holds **four positives**, giving a 95% interval on AUC of
[0.41, 0.99] — an interval that contains chance — and the smallest training fold
supports **zero** predictors at ten events each. The only variant every fold
supports is *any fee-bearing sale* (425 positives at a 15.6% base rate, 5/5
folds). €1m survives as a secondary with a MARGINAL verdict recorded beside it.
The brief asks that inadequate sample sizes be reported rather than worked
around; this is that report.

**Track 1's coverage advantage is smaller than the phrase that recommended it.**
Compensation is near-complete as a *feature* — 98.7% of panel rows carry one.
As a *label* two seasons on it is **66%**, because a compensation figure for
season T+2 exists only if the player is still in MLS in T+2. The missing third
is exit from the league, an outcome the survivorship analysis already measures,
not a gap in the data. Track 1 remains the better-powered track; it is not the
near-complete one.

**Roughly 30% of MLS regulars cannot be matched to Transfermarkt, and that is a
coverage property, not a matching failure.** Of the largest non-matching bucket,
86.2% are unrelated people who merely share a birth date, and 93.7% have no
record under their name anywhere in Transfermarkt's 50,149-player universe.
Matt Besler, Jeff Larentowicz and Darlington Nagbe return zero rows despite
substantial MLS careers and live Transfermarkt pages. No matcher improvement
recovers them.

**Missingness is informative, and measured.** Players who leave MLS are 14.6
percentage points less likely to be matched. On the panel, players with no
valuation at the prediction date are older, play less and earn less than half as
much. Market value is therefore never imputed as missing-at-random, and every
Track 2 result is reported on both the full frame and the matched subset.

**The entity resolution has a measured error rate, and the matcher was rebuilt
around it.** A hand-adjudicated sample of the non-exact tiers found the error
rate is not one number: 100% for name-only matches, 75% for fuzzy ones, and — once
they were separated out — 60% for matches sharing only a *given* name, against 0%
for matches sharing a surname. Quote the tier, never a pooled figure. The two weak
tiers no longer merge at all; they record a candidate and wait for a reviewer.
That costs 1.4pp of raw coverage (69.8% → 68.4%, 68.6% after human verdicts) and
removes an estimated eight wrong merges. Held against the adjudications with all
human verdicts withheld, the policy alone rejects **all seven** pairs the
reviewer judged wrong and keeps 30 of the 33 judged right.

**A league-strength adjustment is not feasible here, and none will be invented.**
Of 1,036 players who entered MLS and 651 who left, **zero** have performance
observed on the other side — the input the brief's preferred estimator requires.
The obvious fallback fails for a subtler reason: the club table covers first
tiers only, so *which* counterpart leagues lose their label is decided by league
standing itself, making any ordering estimated from the survivors partly an
artefact of the source's coverage.

**The transfer target is probably underpowered, and that was established before
anything was built on it.** Across 2015–2026 there are 156 MLS outbound moves at
€1m or above and 47 at €5m — roughly four a season at the higher threshold. A
calibrated classifier is not credible at €5m, and the power check is
pre-registered with a stated willingness to report failure.

---

## 12. Salary and market value are not independent — and this is not a footnote

MLS salaries are **public**. The MLSPA publishes every player's compensation
twice a year, and Transfermarkt's valuers can read it. So a finding that salary
predicts future market value is ambiguous between two very different readings:
salary carries real information about the player, or valuers price the salary
guide into their valuations.

The discriminating test compares two targets. Compensation — which no
Transfermarkt valuer touches — against market value, which they set outright. On
held-out seasons, salary's partial correlation after controlling for performance
is **0.73 on the clean track and 0.40 on the contaminated one**: the *opposite*
of what the naive contamination story predicts.

That relocates the problem rather than dissolving it, because the clean track
has its own confound — compensation is mechanically autocorrelated through
contracts and options. What the pair does establish is a **ceiling**: salary
adds 0.087 R² over performance on the market-value target in total, so whatever
share of that is valuer behaviour, the quantity is too modest to carry a strong
claim in either direction.

**Any result this project reports on the "does salary add information" question
will carry that attribution attached.** The Phase 5 test is pre-registered
before results are visible, and this limitation also appears in
[MODEL_CARD.md](MODEL_CARD.md) rather than only in the methodology.

---

## 13. Limitations, stated plainly

**Track 2 — the market-value track, which is the headline framing a sporting
director recognises — runs on three cohorts at a three-year horizon and four at
two years. Rolling-origin validation over three cohorts yields one or two honest
test folds: enough to report an out-of-sample number, not enough to claim a
stable one. Track 2 is closer to a well-instrumented case study than to a
fully validated model, and this document will not soften that later.**

Track 1 — compensation progression, at 8–9 cohorts and near-complete coverage —
carries the project's statistical weight, and carries proportionally more of it
than Phase 1 anticipated.

Beyond that:

- Historical roster designation (DP, U22, Homegrown) does not exist as data.
  What exists are two labelled proxies with measured accuracy and measured
  over-identification.
- Transfer *type* is unavailable: a fee of zero conflates free transfers, loans,
  out-of-contract moves and undisclosed fees.
- No injury history, no contract history, no non-penalty xG, no raw defensive
  counting statistics.
- The market-value layer is survivorship-filtered by construction.
- Transfermarkt's own terms prohibit scraping and AI/ML training on its content.
  This project never touches transfermarkt.com and uses only a CC0
  redistribution — but a redistributor's CC0 declaration may not extinguish
  upstream rights. The conflict is disclosed rather than glossed, and the
  pipeline runs without the layer.

---

## 14. Practical scouting application

*Pending — Phase 6–7.* The intended shape: an opportunity board a sporting
director can sort, a player profile that says why the model likes a player and
what would make it wrong, historical comparables with their subsequent
trajectories, and an explicit list of the questions a human scout should go and
answer.

## 15. What should be investigated next

*Pending completion.* Three items are already fixed:

1. **Track 1 must beat the naive previous-salary baseline, not report alongside
   it.** Pre-registered as a Phase 5 gate condition before any model exists,
   because a criterion written after seeing results is not a criterion.
   Compensation is mechanically related to its own past through contracts and
   options, so a model predicting next year's salary from this year's will look
   strong while containing no information about players. Salary's incremental R²
   is **0.350 on the compensation target against 0.087 on market value** — the
   0.087 is the stated reference point, and if a Track 1 model's entire margin
   over the baseline is smaller than the mechanical component, the write-up will
   say so.
2. **`comp_above_max_budget_charge_estimated` is a compensation tier, not a DP
   flag, and the MLS-specific analysis must not treat it as one.** It fires on
   85% of club-seasons against a three-player limit. Renamed from
   `is_high_earner_estimated` in Phase 4 so the sentence that misuses it has to
   misuse it visibly.
3. **The 2020 season is atypical on several axes at once** — COVID-shortened, a
   single December MLSPA release rather than the usual two, 466 qualifying
   players. Its inclusion is a judgement call and should run as a documented
   sensitivity arm rather than folding silently into the primary window.

---

*Every figure above is produced by code in this repository. Reproduction
commands are in [METHODOLOGY.md](METHODOLOGY.md) and [README.md](README.md).*
