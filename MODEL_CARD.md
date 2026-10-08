# MODEL_CARD.md

**Status: complete, 7 of 7 phases. Every performance figure below is out-of-sample.**

This card was first written at Phase 3, before any model existed, because the
limitations that govern how the model may be read were already known and
measured. Writing them down after results exist invites the temptation to soften
them. Results were added as each phase ran; no performance figure appears here
that has not been produced by committed code.

Last updated: Phase 7 (dashboard, scouting layer, documentation).

---

## Intended use

**A decision-support tool for shortlisting MLS players for further scouting.**

It is intended to answer *"which players should an MLS club investigate
further, and why?"* — not *"player X is worth $Y"*. Outputs are inputs to a
scouting process, never a substitute for one.

### Out of scope

- Setting or negotiating a transfer fee or a salary.
- Any decision about an individual's employment or compensation taken on the
  model's output alone.
- Ranking goalkeepers against outfield players. They are modelled separately and
  are not comparable on a common scale.
- Any claim about causation. The model associates observed characteristics with
  subsequent outcomes in historical data. It does not establish that any
  characteristic *caused* an outcome.

---

## Inputs

One row per **prediction point**: a player, a feature season `T`, and a
prediction date of **1 February of T+1**.

Every input was knowable on that date. Monetary values are joined as-of and
carry their own observation date and staleness; transfers are expanded into
plausible event intervals and classified before contributing to any count.
Full column-level detail: [DATA_DICTIONARY.md](DATA_DICTIONARY.md). Leakage
verdict per column: [LEAKAGE_AUDIT.md](LEAKAGE_AUDIT.md).

**80 engineered features**, in `data/processed/model_frame.parquet`: per-90
rates rather than totals, goals-added above a positional average, availability
against the club's own fixture count, team context, a possession-adjusted
defensive rate, a separate goalkeeper set, trajectory lags and deltas, and an
expanding-window age curve. Two properties are worth stating on the card rather
than only in the methodology:

* **Goalkeepers and outfielders never share a scale.** Outfield columns are null
  for keepers and goalkeeper columns null for everyone else, enforced on the
  table itself. Any ranking that mixes them is a bug, not a judgement call.
* **Team-relative features are null for a multi-club season.** ASA pools those
  seasons across clubs and publishes no per-club minutes split, so a
  team-relative quantity has no referent there. It is left missing rather than
  approximated.

| Group | Source | Coverage |
| --- | --- | --- |
| Performance, playing time, position | American Soccer Analysis | ~100%, 2015–2025 |
| Compensation (base, guaranteed) | MLSPA via ASA | 99.9% of the modelling population |
| Market value | Transfermarkt CC0 redistribution | 65.2% of the modelling population at the prediction date |
| Transfer history | Transfermarkt CC0 redistribution | interval-classified; ambiguous events excluded |
| Roster status | *Derived proxies only* — see Limitations | `_estimated`, never observed |
| Age curve | Derived, expanding window | 78% — null until three prior seasons exist |

Deliberately excluded, with reasons, in [DATA_DICTIONARY.md](DATA_DICTIONARY.md):
present-day market value, highest-ever market value, contract expiry, current
club, last season, international caps, ASA's career-season list.

---

## Outputs

`src.models.train` fits three targets, all at T+2. The other targets built in
Phase 4 are carried as observed outcomes for the backtest and the signal tests
and have no fitted model of their own.

| Output | Target | Status |
| --- | --- | --- |
| Projected compensation at T+2 | `target_log_comp_t2` | **Modelled.** 66% label coverage where the horizon has arrived |
| Projected market value at T+2 | `target_log_mv_t2` | **Modelled.** 49% coverage; T+2 is primary |
| Ordering by likelihood of a fee-bearing outbound sale | `target_any_fee_transfer_t2` | **Modelled**, rank only. 425 positives at a 15.6% base rate, every fold passing the power check |
| Projected compensation / market value at T+3 | `target_log_comp_t3`, `target_log_mv_t3` | Built, not fitted. 53% / 43% coverage |
| Breakout | `target_comp_doubled_*`, `target_mv_doubled_*` | Outcome only. Base rates 20–36% |
| **€1m+** sale | `target_significant_transfer_t2` | Outcome only, **MARGINAL** on the power check |
| **€5m+** sale | — | **DROPPED.** Not powered; see Limitations §6 |
| Fee magnitude given a sale | `target_max_transfer_fee_eur_*` | Outcome only, conditional on a sale — a zero fee and no sale are different states |
| Opportunity Score | — | **Built.** A weighted rank over five components, each labelled *observed* / *estimated* / *predicted*; weights in `config/config.yaml` |

One planned output was dropped on a power check rather than attempted and
quietly caveated. The brief's instruction — *"Do not force conclusions when
sample sizes are inadequate"* — is binding, and reporting a failure is an
acceptable outcome.

---

## Performance — measured, out-of-sample

Expanding-window rolling-origin validation, five scored folds (2019–2023).
Hyperparameters chosen inside each training fold. Full per-fold tables in
`reports/model_performance.md`.

| Target | Naive bar | Best model | **Margin — the headline** | Beats bar |
| --- | ---: | ---: | ---: | --- |
| Compensation at T+2 (R²) | 0.608 | 0.715 LightGBM | **+0.107** | 5/5 folds |
| Market value at T+2 (R²) | 0.361 | 0.638 LightGBM | **+0.277** | 5/5 folds |
| Any fee-bearing sale, 2 years (AUC) | 0.702 | 0.775 LightGBM | **+0.074** | 5/5 folds |

**Read the margin column, not the level column, and this is most important on
Track 1.** An R² of 0.715 on compensation at T+2 is close to uninformative on
its own: the target is mechanically persistent — contracts, raises and options
tie next year's salary to this year's — and 94% of the model comes from one
feature family, the monetary block, which scores 0.670 by itself. The naive
"know only his current price" bar already reaches 0.608. What the model adds
beyond the price is **+0.107**, and that is the number that means something.

The same caution applies less sharply to Track 2, where the bar is far weaker
(0.361) because a valuation two years out has moved much more than a salary
has — which is why the dual-track design earns its keep.

**Regularised linear models do not clear the Track 1 bar** — ridge 0.579 and
elastic net 0.588 against a bar of 0.608, beating it in 2 of 5 folds. On that
target an 83-feature linear model is worth slightly less than one variable,
which is what DISCOVERY §8.2 predicted from compensation's mechanical
persistence.

**Prediction intervals are calibrated and wide.** Split conformal: Track 1
covers 78.4% at a nominal 80% and 89.7% at 90%, on 5 of 5 folds; Track 2 covers
77.9% and 88.4%, on 4 of 5. A calibrated 90% interval on Track 1 spans a factor
of **4.6** — for a $500k player, roughly $235k to $1.1m. Honest, and not
precise. Say both.

**The classifier's probabilities are not calibrated.** AUC 0.775 means the
ordering is good; Brier skill of +0.041 over the base rate and a calibration gap
reaching 0.180 mean the numbers attached to that ordering are not probabilities.
Isotonic recalibration doubles the skill to +0.084 and narrows the worst gap to
0.159 — an improvement, not a fix — and, being monotone, leaves the ranking
untouched. **Use it to rank a shortlist, not to quote a percentage.**

### Historical performance detail

Fold-level results are reported individually in `reports/model_performance.md`,
never only as a mean, with label coverage in the same row as every metric.

**No target shows a material fold trend.** The largest implied movement across
the panel is 0.038 of R², below the threshold at which a slope is worth the
word, so no claim is made that the model is improving or degrading over time.
Track 2's apparent movement additionally reverses sign once folds are matched on
label coverage, which is a second reason not to read it.

**A dependence that is reported rather than removed:** a player appears in
several seasons, so a test fold contains players the training folds have seen in
earlier years. That is the prediction being made, not a leak, but it correlates
errors within a player and makes each fold's standard error optimistic.

---

## Intended use, restated after the backtest

**Use it to order a shortlist for human scouting.** In a twenty-player backtest
across 2019–2023 the ordering delivered a median log market-value growth of
+0.917, against +0.876 for picking the cheapest available players and −0.098 for
picking at random. The margin over random is large. The margin over cheap sits
inside the bootstrap interval. So the defensible claim is that the model is a
better starting point than chance, and not that it beats a naive budget rule.

**Know what this evaluation could have seen.** Given five seasons, twenty-player
portfolios and the observed season-to-season variance, **an edge smaller than
0.54 log points of market-value growth would not have been distinguishable from
zero** at 80% power. That is a 72% difference in end-of-window value. Two-sided
α = 0.05, paired across seasons, and the floor's own 95% interval runs 0.32 to
1.55.

The observed edge over the cheapest-players rule is +0.041, thirteen times below
that floor. **This model card can tell you the model does not have a large edge
over a naive budget rule. It cannot tell you whether it has a useful one.** No
user should read the backtest as though it could.

**Do not apply the change-based signals to a player in his first MLS season.**
They are undefined there. That is 22% of the population, and it is the part that
appreciates while the rest declines and breaks out at roughly twice the rate. Any
null result for those signals describes the other population.

**Do not treat the board as covering the market.** In the most recent season it
ranks 449 of 559 players. The other 110 have no external valuation, three of the
five score components need one, and their mean compensation is $532k against
$808k for the players it can rank. The tool is blind to a fifth of the market,
skewed toward the cheap end. That is §10.3's survivorship problem reaching the
product.

**Do not use the sale probability as a probability.** Rank only.

**Do not use a point prediction without its interval.** A calibrated 90% interval
on compensation spans a factor of 4.6.

**Do not read the undervaluation residual as undervaluation without controlling
for age.** Against price alone, the compensation residual's association with
subsequent appreciation runs in the *opposite* direction to the undervaluation
story — overpaid players appreciate — because the residual is substantially an
age proxy. Once age is in the baseline the direction corrects and the increment
falls by two-thirds.

**Do not apply the Opportunity Score to a player it cannot score.** It needs a
market value for three of its five components, so it covers 59–80% of the
population depending on season, and the players it cannot score are
systematically cheaper. An ASA-only formulation covering everyone is weaker and
complete; which one is appropriate depends on whether the untracked players are
part of the question.

---

## Limitations

These are measured, not anticipated. Each links to the report that produced it.

### 1. Track 2 is a case study, not a validated model

The market-value track — the headline framing a sporting director recognises —
runs on **three cohorts at a T+3 horizon and four at T+2**, at roughly 69%
entity resolution, with non-random missingness. Rolling-origin validation over
three cohorts yields one or two honest test folds: enough to report an
out-of-sample number, not enough to claim a stable one.

**Track 2 is closer to a well-instrumented case study than to a fully
validated model.** That characterisation is deliberate and is not softened
anywhere else in this project's documentation. Track 1 (compensation progression),
with 8–9 cohorts at near-complete coverage, carries the statistical weight.

### 2. Salary and market value are not independent

MLS salaries are public. The MLSPA publishes every player's compensation twice a
year, and Transfermarkt's valuers can read it. A finding that salary predicts
future market value is therefore ambiguous between *salary carries information
about the player* and *valuers price the salary guide into their valuations*.

Measured (`reports/salary_contamination.md`): on held-out seasons, salary's
partial correlation with the target after controlling for performance is **0.73
on the compensation track** (which valuers do not touch) against **0.40 on the
market-value track** — the opposite direction to what the naive contamination
story predicts. That relocates the problem rather than dissolving it, because
the compensation track has a confound of its own: compensation is mechanically
autocorrelated through contracts and options.

**What this bounds:** salary adds 0.087 R² over performance on the market-value
target in total. Whatever share of that is valuer behaviour, the whole quantity
is too modest to support a strong claim in either direction. **Any brief §32
result must be reported with this attribution attached**, and the Phase 5 test
is pre-registered before results are visible.

### 3. Roster status is estimated, never observed

Historical DP / U22 / Homegrown designation is not available as structured data.
Two proxies exist, both suffixed `_estimated`:

- **`comp_above_max_budget_charge_estimated`** — compensation above the season's published
  Maximum Salary Budget Charge. Recall on 20 hand-checked Designated Players is
  100%, but **236 of 277 club-seasons (85%) exceed the league's three-DP limit**
  under this flag, up to 11 at one club. Targeted Allocation Money buys budget
  charges down, so this is a **compensation tier, not a DP proxy**, and must
  never be presented as designation.
- **`u22_slot_eligible_estimated`** — eligibility, not occupancy. Whether a club
  actually used a U22 slot is unobservable. 14 player-seasons are flagged both
  U22-eligible and high-earning, which is the visible boundary between the U22
  and Young DP mechanisms rather than an error.

### 4. Market-value coverage is survivorship-filtered

The CC0 Transfermarkt redistribution prunes players who exit its covered
competitions. Phase 2 measured the consequence: players who leave MLS are
**14.6 percentage points** less likely to be matched and **15.2 points** less
likely to hold a valuation. Phase 3 confirmed it on the panel — players without
a valuation at the prediction date are older (28.2 vs 27.1), play less (1,521 vs
1,891 minutes) and earn less than half as much ($201,614 vs $443,750).

**Market value is never imputed as missing-at-random.** `tm_matched` and
valuation presence travel as observed covariates; every Track 2 result is
reported on both the full ASA frame and the matched subset; Track 1 is the
control.

### 5. Entity resolution carries a measured error rate, and it is per tier

68.6% of the modelling population resolves to Transfermarkt. **There is no single
error rate for this crosswalk and a pooled one should not be quoted.** On the
hand-adjudicated sample, matches resting on a shared surname or a name-order
variant were 0/30 wrong; matches resting on a shared given name, a fuzzy score or
a name alone ran 60–100% wrong. Only the first group is merged. The rest are
recorded as proposals that no downstream join can see, and enter the map only on
a reviewer's verdict.

Consequences for anyone using a market-value figure: `matching_method` and
`accepted_via` travel with every row, the per-tier rates are tabulated in
`DATA_DICTIONARY.md`, and 31.4% of the population carries no Transfermarkt record
at all — retained with a reason code, never dropped. See
`reports/identity_review.md`.

### 6. The €5m transfer target is not powered, and is not modelled

Checked before the threshold was chosen, not after. At a €5m threshold the
smallest rolling-origin test fold holds four positives; the 95% interval on AUC
at a reference value of 0.70 is [0.41, 0.99], which contains chance, and the
smallest training fold supports zero predictors at ten events each. **No result
will be published for a €5m significant-transfer classifier.**

The primary transfer target is *any fee-bearing sale* (425 positives, every fold
passing). A €1m threshold is built as a secondary target and carried as an
observed outcome. Its power verdict is MARGINAL — 2 of 5 folds — and no model
is fitted to it. See `reports/transfer_target_power.md`.

Note also that this target is undefined for a player with no Transfermarkt
record, and that match coverage rises from 30% (2015) to 87% (2023). The early
folds are thin for a coverage reason, not a modelling one.

### 7. No league-strength adjustment exists

Performance before entry to and after exit from MLS is unobserved for **every
one** of the 1,036 arrivals and 651 departures in the panel — the input the
brief's preferred estimator requires. The fallback of stratifying by league
label is unusable because the club table covers first tiers only, so *which*
counterpart leagues go missing is decided by league standing itself.

**No league-strength coefficient is published, and no value or projection is
adjusted for "league quality".** See `reports/league_strength_scope.md`.

### 8. What the data cannot see at all

Injury and availability history. Contract length and expiry. Transfer type
(fee = 0 conflates free, loan, out-of-contract and undisclosed — there is no
`transfer_type` column). Non-penalty xG as a separate field. Raw defensive
counting statistics. Loan status. Anything a scout observes in person:
temperament, adaptation, injury risk, tactical fit, character.

### 9. Prediction-date caveat

Every feature assumes a 1 February of T+1 prediction date, which is only
defensible because season-T aggregates are complete by then. Any move to
mid-season prediction invalidates the season-complete features at once. In 2015
specifically, the most recent market value at that date is a median 337 days
old.

---

## Potential biases

- **Survivorship** — the market-value layer over-represents players who stayed
  in covered competitions. Measured; see Limitation 4.
- **Selection in transfer fees** — fees are observed only for players who
  transfer, and only when reported. 369 of 1,578 MLS outbound moves since 2015
  carry a positive fee.
- **Reporting** — fee figures are reported values, not audited ones, and
  Transfermarkt revalues *in response to* transfers.
- **Compensation structure** — MLS roster mechanics (DP, TAM, GAM) distort the
  relationship between compensation and player quality in ways the data cannot
  fully expose.
- **Regime shift** — 2023 onward includes an unprecedented spending and
  attention shift in MLS. Stability across 2022→2024 needs explicit checking
  (brief §48).
- **Position and sample imbalance** — attacking midfielders are 256 of 5,515
  population rows; goalkeepers 420. Group-level conclusions at those sizes will
  be reported with their n, or not reported.

---

## Appropriate interpretation

Say: *"the model associates this player's observed characteristics with
subsequent value appreciation in historical data."*

Do not say: *"this player is undervalued"*, *"this feature caused the player to
be worth more"*, or *"the model identifies the best players"*.

A residual is not undervaluation. A predicted value is not a future value. A
market value is not a player's worth. A salary is not an acquisition cost. Each
of those distinctions is maintained in the code, the column names and the
documents, and is expected to be maintained by anyone reading the output.

---

## Ethical and licensing considerations

Transfermarkt's terms of use prohibit scraping and the use of its content for
AI/ML training. **This project never accesses transfermarkt.com.** It consumes
only a third-party CC0 redistribution, and a redistributor's CC0 declaration may
not extinguish rights attaching upstream. The conflict is disclosed rather than
glossed, and the market-value overlay is isolated behind a configuration flag:
the pipeline runs end-to-end and produces a complete deliverable with it
disabled, verified as part of the Phase 2 gate.

The model concerns the professional valuation of players whose compensation is
already public through their union. It should not be used to make individual
employment decisions without human review, and its outputs about any individual
carry the uncertainty documented above.
