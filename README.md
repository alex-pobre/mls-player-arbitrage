# MLS Player Arbitrage

**A recruitment decision-support system for Major League Soccer.**

> **Status: Phase 6c of 7 complete.** Data foundation built and validated, the
> point-in-time panel assembled and audited, features and targets built on top
> of it, models fitted and temporally validated, the recruitment signal
> backtested against the alternatives it has to beat, and the evaluation's own
> statistical power measured. Every number below the fold is out-of-sample — see
> [PROJECT_BRIEF.md](PROJECT_BRIEF.md) §45.

---

## The result, stated precisely

This project set out to find undervalued MLS players. Its most defensible output
is a measurement of what it could and could not have found.

**The apparatus works.** A point-in-time panel with an audited leakage boundary,
rolling-origin validation, pre-registered gate conditions written before each
phase ran, calibrated prediction intervals, and a portfolio backtest against
every naive alternative the brief names. Against random selection the model's
twenty-player shortlist returns **+0.917** median log market-value growth to
**−0.098** — a large, unambiguous margin at *p* = 0.001.

**And the apparatus can measure its own limits, which is the finding.** Against
the alternative that actually matters — simply picking the cheapest available
players — the model returns **+0.917 to +0.876**, and a power calculation says
that comparison could never have settled the question:

> Given five seasons and twenty-player portfolios, **an edge smaller than 0.54
> log points of market-value growth — a 72% difference in end-of-window value —
> would not have been distinguishable from zero** at 80% power. The observed edge
> is **+0.04**, thirteen times below that floor.

**So the negative result is not "no undervaluation signal exists."** It is that
*this design could not have detected a signal of useful size, while having ample
power for a large one.* The evaluation bounds the effect from above and not from
below, and every conclusion in this repository is written to that standard.

Three further findings survive at that level of precision:

- **Ranking on current performance destroys value.** Every performance-ranked
  baseline is negative; ranking on current market value returns **−0.533** with
  76% of the portfolio falling. This effect is far above the detection floor.
- **Salary carries information a third-party valuation does not.** The
  compensation residual predicts forward outcomes; the market-value residual
  fails on every one.
- **The change-based signals are blind to 22% of the population** — players in
  their first MLS season — and that group appreciates where the rest declines
  and breaks out at nearly twice the rate.

---

## The question

Can we identify MLS players who are currently potentially undervalued and likely
to increase substantially in value within the next 2–3 years?

The output is deliberately **not** "Player X is worth $Y". It is *"which players
should a club investigate further, and why"* — a decision-support tool that
recommends targets for human scouting, not a replacement for it.

## Why MLS

MLS is one of the few leagues where **player compensation is public**. The MLS
Players Association publishes base salary and guaranteed compensation for every
player under contract, twice a year, with a publication date attached. That
turns a question normally answerable only inside a club — *is this player's
output worth what he costs?* — into one answerable from open data.

It also has an unusual roster economy (Designated Players, U22 Initiative,
Homegrown rules, allocation money) that makes valuation genuinely league-specific
rather than a generic transfer-market exercise.

---

## Data

Two tiers, deliberately separated.

**Tier A — the spine (complete, no entity resolution needed).**
[American Soccer Analysis](https://www.americansocceranalysis.com/) covers MLS
**2013–2026** and serves performance *and* MLSPA compensation under one stable
`player_id`. Observed join rate between them: **~100% every season**.

- Expected goals, expected assists, shots, key passes
- Goals Added (g+) by action type — position-neutral value, including defensive
- Expected passing, progressive distance, share of team touches
- A separate goalkeeper model (never compared to outfielders)
- Team-season context
- Base salary and guaranteed compensation, each stamped with its MLSPA release date

**Tier B — the overlay (partial, optional, licence-encumbered).**
Market values and transfers from the CC0
[`transfermarkt-datasets`](https://github.com/dcaribou/transfermarkt-datasets)
redistribution.

This tier is **optional by construction**. Set
`enable_market_value_overlay: false` and the pipeline still runs end to end and
produces a complete deliverable.

### Licensing — stated plainly

transfermarkt.com's terms of use §11.1 prohibits automated access *and* use of
its content "for the training or development of artificial intelligence". **This
project never contacts transfermarkt.com.** It consumes only the third-party
CC0 redistribution. A CC0 declaration by a redistributor may not resolve
restrictions attaching to the upstream source, and that unresolved conflict is
documented rather than glossed — see [DATA_SOURCES.md](DATA_SOURCES.md) §4.

No data is committed to this repository. `data/` is gitignored in full.

---

## What the data can and cannot support

Established empirically in Phase 1 and corrected in Phase 2:

| | Track 1 — compensation | Track 2 — market value |
| --- | --- | --- |
| Coverage | ~100%, 2013–2026 | 28% (2015) → 92% (2025) |
| Cohorts at T+3 | 8 | **3** |
| Entity resolution needed | none | 68.6% matched, zero errors observed in the merged tiers |
| Target coverage where the horizon has arrived | 66% at T+2 | 49% at T+2 |
| Survivorship bias | none detected | **confirmed present** |

**The binding constraint is market value, not performance.** Market-value
coverage of the MLS population only passes 70% in 2021, which leaves three
cohorts at a three-year horizon. Compensation progression therefore carries the
statistical weight, and market value provides the framing a sporting director
recognises. Whether the two agree is itself a required deliverable.

### Three limitations worth knowing before reading any result

1. **Survivorship.** The Transfermarkt redistribution prunes players who leave
   the covered competitions. Players who exited MLS are matched at **42.5%**
   versus **57.1%** for those who stayed — a 14.6pp gap. Missingness is
   therefore *informative*: "no market value observed" partly encodes the
   outcome. Quantified in
   [`reports/survivorship_analysis.md`](reports/survivorship_analysis.md).

2. **Transfer events are scarce.** Across 2015–2026 there are 369 MLS outbound
   moves with a reported fee, and only 47 at or above €5m. The modelled
   threshold is €1m (n=156, base rate ~2.8%). Higher thresholds are reported as
   distribution context, not modelled.

3. **No transfer type exists.** A zero fee conflates a free transfer, a loan, an
   out-of-contract departure and an undisclosed fee. There is no column that
   separates them.

4. **Track 2 is a case study, not a validated model.** Three cohorts at a
   three-year horizon yields one or two honest test folds — enough to report an
   out-of-sample number, not enough to claim a stable one. Stated the same way
   in [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md) and
   [MODEL_CARD.md](MODEL_CARD.md), and it will not be softened later.

---

## What the models do, stated as a margin

Five expanding-window rolling-origin folds, 2019–2023. LightGBM on all three
targets; ridge and elastic net fail the compensation bar and are reported
failing it.

| Target | Naive bar | Best model | **Margin — the headline** | Beats bar |
| --- | ---: | ---: | ---: | :---: |
| Compensation at T+2 (R²) | 0.608 | 0.715 | **+0.107** | 5/5 |
| Market value at T+2 (R²) | 0.361 | 0.638 | **+0.277** | 5/5 |
| Any fee-bearing sale by T+2 (AUC) | 0.702 | 0.775 | **+0.074** | 5/5 |

**The right-hand column is the result. The level column is not, and on
compensation the level is close to uninformative.** That target is mechanically
persistent — contracts, raises and options tie next year's salary to the one
already known — and 94% of the compensation model comes from a single feature
family, which scores 0.670 alone against a full model of 0.715. Knowing nothing
but the player's current price already reaches 0.608. So **+0.107** is what the
model adds, and that is the claim. It is not a large margin and is not described
as one, here or anywhere else in this repository.

Two more results that a reader should have before the rest:

- **Prediction intervals are calibrated and nearly unusable.** A 90%
  compensation interval covers 89.7% empirically and spans a factor of **4.6** —
  $235k to $1.1m on a $500k player. Both halves of that sentence are the
  finding.
- **The sale classifier ranks and does not measure.** AUC 0.775 is a usable
  ordering; a Brier skill of +0.041 over the base rate means the probabilities
  attached to it are not probabilities. It is used as a rank and never as a
  percentage.

Per-fold tables, with label coverage in the same row as every metric, are in
[`reports/model_performance.md`](reports/model_performance.md).

---

## Does the signal beat "pick cheap players"?

That is the question Phase 6 exists to answer, and the answer has three parts
that do not all agree.

**In a nested test, yes.** Against a baseline that already knows both of a
player's prices, the model's predicted market-value growth adds **+0.220 R²** on
subsequent growth and **+0.082 AUC** on breakout, in 5 of 5 folds.

**In a twenty-player shortlist, not distinguishably.** A club picking on the
model would have seen a median log market-value growth of **+0.917** against
**+0.876** for simply picking the cheapest players and **−0.098** for picking at
random. The bootstrap intervals for the first two overlap heavily. The model
beats random comfortably and beats cheap marginally, and only the first of those
is a claim this project will make.

**And the undervaluation residual points the wrong way.** Players paid *more*
than their performance implies are the ones who appreciate — the coefficient is
positive in 5 of 5 folds. Adding age to the baseline explains most of it (MLS
pays veterans more, so young players look overpaid for their output, and young
players appreciate) and leaves a smaller signal pointing the right way. The
increment falls from +0.031 to +0.011.

Two results worth more than the ordering:

- **Ranking on current performance destroys value.** Every performance-ranked
  baseline is negative, and ranking on current market value is **−0.533** with
  76% of the portfolio falling in value. The best current performers are older
  and already priced.
- **Salary carries information a third-party valuation does not.** The
  compensation residual predicts forward outcomes; the market-value residual
  fails on every one. A Transfermarkt valuation is already partly a model of age
  and performance, so its residual has been spent before this project sees it.

The Opportunity Score is an **ordering, not an expectation** — the sale
classifier's probabilities are not calibrated, so nothing here multiplies one by
a value and calls the product a surplus. It is `QUALIFIED` for stability: mean
top-20 overlap 0.61 under specification changes, and that average conceals 0.94
stability to input noise against **0.41** to how its components are weighted.

Full tables in
[`reports/business_evaluation.md`](reports/business_evaluation.md).

**A post-hoc exploration then tried to beat that answer and did not.** Three
further §31 signal classes — production trajectory, playing-time growth, and
deviation from a position-specific ageing curve — were run through the same
apparatus with age controlled from the start. Two carry nothing. The third is
three times the pre-registered signal, does not survive a change of model
family, and ranks a twenty-player portfolio at **−0.141** median log growth,
worse than random. Details in [PHASE6B_REVIEW.md](PHASE6B_REVIEW.md) and
METHODOLOGY §19–20, labelled post-hoc throughout.

**The detection floor above is what that comparison is worth.** The +0.041 gap
between the model and the cheapest-players rule sits thirteen times below the
smallest difference this design could have resolved, so it is not evidence of a
small edge — it is the absence of evidence either way.

One further gap, in the same spirit: the change-based signals cannot score a
player in his **first MLS season** — 22% of the population, and the part of it
that appreciates (+0.101 mean log growth against −0.148) and breaks out at 28%
against 16%. Their null verdicts describe the other population, and are labelled
that way throughout. See [PHASE6C_REVIEW.md](PHASE6C_REVIEW.md) and METHODOLOGY
§21.

That exploration did produce one constructive result. Track 1's target was
compensation *level* at T+2, which is largely a number the model already holds:
knowing a player's current salary explains **61%** of his salary two years later
and **none** of his salary growth. On a properly de-persisted growth target the
R² falls from 0.715 to 0.253 and the margin over the naive baseline rises from
**+0.107 to +0.285**. Lower R², better model — which is why the margin is the
number this repository reports.

---

## Running it

Requires **Python 3.12** (pinned deliberately — SHAP/LightGBM/CatBoost wheel
availability lags the newest CPython, and on Windows a missing wheel means a
Visual C++ source build).

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows;  source .venv/bin/activate on POSIX
pip install -r requirements.txt
```

Pipeline, in order:

```bash
python -m src.data.acquire_asa            # ~130 season-scoped API calls, cached
python -m src.data.acquire_transfermarkt  # 5 CC0 tables (~17 MB)
python -m src.data.build_interim          # typed Parquet tables
python -m src.data.identity               # player_identity_map + review queue
python -m src.data.identity_review        # scores the hand-adjudicated sample
python -m src.data.survivorship           # exit rates, selection-bias analysis
python -m src.data.quality                # 23 checks; exits non-zero on failure
python -m src.data.verify_mlspa           # ASA vs the union's own guides

python -m src.features.panel                     # prediction_points panel
python -m src.features.validate_prediction_date  # the four-calendar validation
python -m src.features.missingness               # brief §12
python -m src.features.league_strength_scope     # brief §15 feasibility
python -m src.features.salary_contamination      # brief §32 diagnostic
python -m src.features.target_power              # run BEFORE choosing a threshold
python -m src.features.build_model_frame         # features + targets
python -m src.features.registry                  # regenerates the two audits

python -m src.models.train                       # baselines FIRST, then models
python -m src.models.diagnostics                 # §19 collinearity, §33 ablation, §23 positions
python -m src.models.report                      # -> reports/model_performance.md
pytest                                           # 276 tests
```

ASA-only tier (no Transfermarkt):

```bash
python -m src.data.build_interim --config config/config.overlay_off.yaml
```

Raw responses are cached, so reruns are cheap. All behaviour is driven by
[`config/config.yaml`](config/config.yaml).

---

## Design decisions that shape everything downstream

**Salary and market value are stored event-grained, not season-grained.** Every
compensation row carries its MLSPA release date; every valuation carries its
observation date. Collapsing either to a season attribute would make
point-in-time joins impossible and turn leakage control into guesswork. This is
the single most important schema decision in the project.

**The population frame comes from ASA, never from match success.** Defining the
modelling population as "players we could match to Transfermarkt" would condition
it on a future property — being retained in a 2026 snapshot.

**Nothing is silently dropped or silently merged.** Unmatched players keep a
reason code. Excluded rows are quarantined with a named reason and counted. Only
an exact name + DOB agreement is accepted without a manual-review flag, and a
matching tier whose measured error rate does not justify merging *proposes* a
candidate rather than merging it.

**Features and targets live in a second table, not in the panel.**
`prediction_points` is the point-in-time raw material and is not rebuilt when a
feature idea changes; `model_frame` is that table plus 80 engineered features
and 16 targets. Both are coverage-guarded — a column in either with no registry
entry fails the build — so the leakage audit cannot drift from the tables it
describes.

**Track 1's target coverage is 66%, not "near-complete".** The compensation
*feature* is near-complete (98.7% of rows). The compensation *label* two seasons
on exists only if the player is still in MLS then, and a third are not. That
missingness is exit from the league — an outcome the survivorship analysis
measures — rather than a data gap, and it is stated because "near-complete
coverage" was the phrase that recommended Track 1 in the first place.

**The API truncates silently, so the pipeline asserts against it.** ASA caps any
response at exactly 10,000 rows with no error and no cursor. Every endpoint is
queried season-by-season and every response — including cached ones — is checked.

**The leakage audit is generated, not maintained.**
[LEAKAGE_AUDIT.md](LEAKAGE_AUDIT.md) and
[DATA_DICTIONARY.md](DATA_DICTIONARY.md) are rendered from a registry that lives
beside the code, and a panel column with no leakage declaration fails the build.
An audit maintained by hand drifts the moment a column is added, and a drifted
audit is worse than none — it reassures a reader about a table that no longer
exists.

**A recorded date is not always an event date.** Transfermarkt rounds a large
share of transfers to a transfer-window boundary. `01-01` *opens* a window that
stayed open into late April or later every season, so it is not knowable on
1 February; `12-31` *closes* a calendar year, and MLS contracts run to that date,
so it is. Events whose plausible interval straddles a prediction date are
counted, excluded from both the feature and target sides, and reported.

---

## Documentation

| Document | Contents |
| --- | --- |
| [DISCOVERY.md](DISCOVERY.md) | Source investigation, architecture, risk analysis, and the Phase 2 corrections (§0.1) |
| [DATA_SOURCES.md](DATA_SOURCES.md) | Every source: coverage, licensing, limitations; four documented rejections |
| [METHODOLOGY.md](METHODOLOGY.md) | Prediction-date convention, point-in-time joins, boundary dating, roster proxies, missingness, contamination, feature engineering, targets, the power check |
| [LEAKAGE_AUDIT.md](LEAKAGE_AUDIT.md) | *Generated.* Structural defences, column-level audit, monetary audit (§20) |
| [DATA_DICTIONARY.md](DATA_DICTIONARY.md) | *Generated.* Every column of both tables, the identity map's per-tier error rates, and every field deliberately excluded |
| [MODEL_CARD.md](MODEL_CARD.md) | Intended use, inputs, limitations — written before the model, on purpose |
| [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md) | The findings, opening with what the evaluation could and could not have detected |
| [DECISION_FRAMEWORK.md](DECISION_FRAMEWORK.md) | Brief §38's seven questions, each answered with what the evidence behind it is worth |
| [SCOUTING_FRAMEWORK.md](SCOUTING_FRAMEWORK.md) | How to read a player report, what the model saw, and what it needs a human to find out |
| [FINAL_REVIEW.md](FINAL_REVIEW.md) | The brief §51 mock professional review, six reviewers, with the objections that stand |
| [PHASE2_REVIEW.md](PHASE2_REVIEW.md) · [PHASE3_REVIEW.md](PHASE3_REVIEW.md) · [PHASE4_REVIEW.md](PHASE4_REVIEW.md) · [PHASE5_REVIEW.md](PHASE5_REVIEW.md) · [PHASE6_REVIEW.md](PHASE6_REVIEW.md) · [PHASE6B_REVIEW.md](PHASE6B_REVIEW.md) · [PHASE6C_REVIEW.md](PHASE6C_REVIEW.md) · [PHASE7_REVIEW.md](PHASE7_REVIEW.md) | Gate reviews |
| [PROJECT_BRIEF.md](PROJECT_BRIEF.md) | Original specification |
| `reports/prediction_date_validation.md` | Generated: the four-calendar validation |
| `reports/identity_review.md` | Generated: per-tier match error rates, and the accept policy they set |
| `reports/missingness.md` | Generated: brief §12, and the minutes-threshold sweep |
| `reports/league_strength_scope.md` | Generated: what §15 can and cannot support |
| `reports/salary_contamination.md` | Generated: the §32 contamination diagnostic |
| `reports/transfer_target_power.md` | Generated: is the transfer target adequately powered? |
| `reports/model_performance.md` | Generated: per-fold results, interval calibration, ablation, position comparison |
| `reports/data_quality.md` | Generated: 23 checks, coverage, missingness |
| `reports/survivorship_analysis.md` | Generated: exit rates, selection bias |
| `reports/mlspa_verification.md` | Generated: ASA vs MLSPA reconciliation |
| `reports/business_evaluation.md` | Generated: the backtest, the signal tests, the Opportunity Score, robustness, and the detection floor |
| `reports/dashboard.html` | Generated: the nine-page dashboard. Open it in a browser — no server needed |
| `reports/scouting_reports.json` | Generated: per-player §37 reports for the current shortlist |

---

## Roadmap

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Discovery — sources, risks, architecture | ✅ complete |
| 2 | Ingestion, entity resolution, data quality | ✅ complete |
| 3 | Panel construction, leakage audit, feature registry | ✅ complete |
| 4 | Features and targets | ✅ complete |
| 5 | Modelling and temporal validation | ✅ complete |
| 6 | Backtest, undervaluation signal, Opportunity Score | ✅ complete |
| 6b | Post-hoc: three further §31 signals, and a growth target | ✅ complete |
| 6c | Post-hoc: the detection floor, and the first-season coverage gap | ✅ complete |
| 7 | Dashboard, scouting layer, comparables, explainability, documentation | ✅ complete |

Each phase ends at a gate: build → test → audit → review → stop.

---

## Attribution

Performance and compensation data: **[American Soccer Analysis](https://www.americansocceranalysis.com/)**.
Compensation originates with the **[MLS Players Association](https://mlsplayers.org/resources/salary-guide)**.
Market values and transfers: **[transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets)** (CC0).
