# MLS Player Arbitrage

**A recruitment decision-support system for Major League Soccer.**

> **Status: complete, 7 of 7 phases.** Data foundation, point-in-time panel,
> features and targets, models, temporal validation, business evaluation,
> product layer. Every number below is out-of-sample.

---

## The result

This project set out to find undervalued MLS players. What it can defend is a
measurement of what it could and could not have found.

Start with the number that matters. Over five seasons of twenty-player
shortlists, **an edge smaller than 0.54 log points of market-value growth would
not have been distinguishable from zero** at 80% power. That is a 72% difference
in end-of-window value. The model's observed edge over simply picking the
cheapest available players is **+0.041**, thirteen times below the floor, at
*p* = 0.79. This design could never have settled that comparison.

So the conclusion is not that no undervaluation signal exists. It is narrower and
more useful: **this evaluation could not have detected a signal of useful size,
while having ample power for a large one.** It bounds the effect from above. It
says nothing about the floor.

The apparatus itself works, and the same power calculation is what shows it. The
model beats random selection by **+0.917 against −0.098** in median log
market-value growth, at *p* = 0.001. Large effects are visible here. The one in
question is not.

Three findings sit far above that floor and can be relied on.

**Ranking on current performance destroys value.** Every performance-ranked
baseline in the backtest is negative. Ranking on current market value returns
**−0.533**, with 76% of that portfolio falling over two years. The best current
performers are older and already priced.

**Salary carries information a third-party valuation does not.** The compensation
residual predicts forward outcomes. The market-value residual fails on every one
of them, which is what you would expect if a Transfermarkt valuation is already
partly a model of age and performance.

**The system is weakest where a scout most wants help.** Players in their first
MLS season are 22% of the population. They appreciate where the rest declines,
+0.101 against −0.148, and break out at 28% against 16%. Every change-based
signal here is blind to all of them.

---

## The question

Can we identify MLS players who are undervalued now and likely to gain
substantial value within two to three years?

The output is not "Player X is worth $Y". It is a shortlist: which players should
a club send a scout to watch, and why. The system recommends investigation. It
does not replace the scout.

## Why MLS

MLS is one of very few leagues where player compensation is public. The Players
Association publishes base salary and guaranteed compensation for every
contracted player, twice a year, each release dated. A question normally
answerable only inside a club becomes answerable from open data: is this player's
output worth what he costs?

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

**The binding constraint is market value, not performance.** Coverage of the MLS
population passes 70% only in 2021, leaving three cohorts at a three-year
horizon. So compensation progression carries the statistical weight and market
value supplies the framing a sporting director recognises. Whether the two agree
is itself a deliverable.

### Four limitations worth knowing before reading any result

1. **Survivorship.** The Transfermarkt redistribution prunes players who leave
   the competitions it covers. Players who exited MLS are matched at **42.5%**
   against **57.1%** for those who stayed, a gap of 14.6 percentage points.
   Missingness is therefore informative. "No market value observed" partly
   encodes the outcome. Quantified in
   [`reports/survivorship_analysis.md`](reports/survivorship_analysis.md).

2. **Transfer events are scarce.** Across 2015–2026 there are 369 MLS outbound
   moves with a reported fee and only 47 at or above €5m. The modelled target is
   any fee-bearing sale. A €1m threshold, n=193, base rate about 7.1%, is built
   as an outcome and is MARGINAL on the power check, so no model is fitted to
   it. Higher thresholds appear as distribution context only.

3. **No transfer type exists.** A zero fee could be a free transfer, a loan, an
   out-of-contract departure or an undisclosed fee. No column separates them.

4. **Track 2 is a case study, not a validated model.** Three cohorts at a
   three-year horizon give one or two honest test folds. That is enough to
   report an out-of-sample number and not enough to claim a stable one.
   [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md) and
   [MODEL_CARD.md](MODEL_CARD.md) say the same thing, and it will not be
   softened later.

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

**Read the margin column. The level column is close to uninformative on
compensation.** That target is mechanically persistent: contracts, raises and
options tie next year's salary to the one already known. 94% of the compensation
model comes from a single feature family, and that family scores 0.670 on its own
against a full model of 0.715. Knowing nothing but the player's current price
already reaches 0.608.

So **+0.107** is what the model adds. It is not a large margin and this
repository does not describe it as one.

Two results a reader should have before the rest.

**Prediction intervals are calibrated and nearly unusable.** A 90% compensation
interval covers 89.7% empirically and spans a factor of **4.6**: $235k to $1.1m
on a $500k player. Both halves of that sentence are the finding.

**The sale classifier ranks and does not measure.** AUC 0.775 is a usable
ordering. A Brier skill of +0.041 over the base rate means the numbers attached
to that ordering are not probabilities, so the system uses the rank and never a
percentage.

Per-fold tables, with label coverage in the same row as every metric, are in
[`reports/model_performance.md`](reports/model_performance.md).

---

## Does the signal beat "pick cheap players"?

Three measurements, and they disagree.

**In a nested test, yes.** Against a baseline that already knows both of a
player's prices, the model's predicted market-value growth adds **+0.220 R²** on
subsequent growth and **+0.082 AUC** on breakout, in 5 of 5 folds.

**In a twenty-player shortlist, not distinguishably.** A club picking on the
model would have seen +0.917 median log market-value growth against +0.876 for
picking the cheapest players and −0.098 for picking at random. The bootstrap
intervals for the first two overlap heavily. The model beats random comfortably
and beats cheap marginally. Only the first is a claim this project makes.

**And the undervaluation residual points the wrong way.** Players paid *more*
than their performance implies are the ones who appreciate. The coefficient is
positive in 5 of 5 folds, which is the reverse of the story the residual was
built to tell. Age explains most of it: MLS pays veterans more, so young players
look overpaid for their output, and young players appreciate. Put age in the
baseline and the increment falls from +0.031 to +0.011, with the sign corrected.
A real signal survives underneath. It is a third the size of the one the naive
residual suggested.

The nested test is the sharper instrument and says yes. The backtest is the one
that resembles a decision and says the question is open. A sporting director is
exposed to the second.

The Opportunity Score is an ordering, not an expectation. The sale classifier's
probabilities are not calibrated, so nothing here multiplies one by a value and
calls the product a surplus. Stability comes out `QUALIFIED`: mean top-20 overlap
0.61 across specification changes. That average hides the useful part. Overlap is
0.94 when the data is perturbed and **0.41** when the component weights change.
Change the weighting and 7 of the 20 names change with it.

Full tables in
[`reports/business_evaluation.md`](reports/business_evaluation.md).

**A post-hoc exploration tried to beat that answer and did not.** Three further
§31 signal classes went through the same apparatus with age controlled from the
start: production trajectory, playing-time growth, and deviation from a
position-specific ageing curve. Two carry nothing.

The third is more interesting. It is three times the size of the pre-registered
signal in the nested test, and it ranks a twenty-player portfolio at **−0.141**
median log growth, worse than random. It also does not survive a change of model
family. A signal can add information at the margin and still be a bad ordering on
its own, and this one selects 27-year-olds who are outperforming their age curve.
[PHASE6B_REVIEW.md](PHASE6B_REVIEW.md) and METHODOLOGY §19–20 carry it, labelled
post-hoc throughout.

**The detection floor above is what that comparison is worth.** The +0.041 gap
between the model and the cheapest-players rule sits thirteen times below the
smallest difference this design could resolve. It is not evidence of a small
edge. It is the absence of evidence in either direction.

A second gap, in the same spirit. The change-based signals cannot score a player
in his first MLS season, which is 22% of the population and the part of it that
appreciates: +0.101 mean log growth against −0.148, breaking out at 28% against
16%. Their null verdicts describe the other population and are labelled that way
throughout. [PHASE6C_REVIEW.md](PHASE6C_REVIEW.md) and METHODOLOGY §21 have the
detail.

The exploration did produce one constructive result. Track 1's target was
compensation *level* at T+2, largely a number the model already holds. Knowing a
player's current salary explains **61%** of his salary two years later and
**none** of his salary growth. Move to a de-persisted growth target and the R²
falls from 0.715 to 0.253 while the margin over the naive baseline rises from
**+0.107 to +0.285**.

Lower R², better model. That is why this repository reports margins.

---

## Running it

**Verified from a cold clone**: `git archive HEAD` into an empty directory, fresh
virtual environment, nothing else on disk. Every command below was run in that
order and every one succeeded. Timings are from that run.

### What you need, and what you do not

Requires **Python 3.12**, pinned deliberately. SHAP, LightGBM and CatBoost wheel
availability lags the newest CPython, and on Windows a missing wheel means a
Visual C++ source build.

**No manual data acquisition.** `data/` is gitignored in full, so a fresh clone
has no data at all — and it does not need any. All three sources are fetched by
the pipeline: the ASA API, the Transfermarkt CC0 redistribution, and the two
MLSPA salary guides used for verification. You need a working internet
connection and nothing else.

```bash
python -m venv .venv
source .venv/Scripts/activate      # Git Bash on Windows
# .venv\Scripts\activate          # PowerShell or cmd
# source .venv/bin/activate        # macOS, Linux
pip install -r requirements.txt    # ~4 minutes
```

### The pipeline, in order

Every stage writes what the next one reads, so the order matters. Times are
wall-clock from the cold-clone run.

```bash
# Acquisition -- the only stages that touch the network.       ~3.5 min total
python -m src.data.acquire_asa            # 130 season-scoped calls, rate-limited to
                                          #   1.5s apart. ~3.5 min, then cached
python -m src.data.acquire_transfermarkt  # 5 CC0 tables, ~17 MB               4s

# Data foundation.                                                        ~20s
python -m src.data.build_interim          # typed Parquet tables
python -m src.data.identity               # identity map; applies the committed
                                          #   adjudications automatically
python -m src.data.identity_review        # scores the hand-adjudicated sample
python -m src.data.survivorship           # exit rates, selection bias
python -m src.data.quality                # 23 checks; exits non-zero on failure
python -m src.data.verify_mlspa           # downloads 2 MLSPA guides, reconciles

# Panel, features, targets.                                               ~25s
python -m src.features.panel
python -m src.features.validate_prediction_date
python -m src.features.missingness
python -m src.features.league_strength_scope
python -m src.features.salary_contamination
python -m src.features.target_power              # run BEFORE choosing a threshold
python -m src.features.build_model_frame
python -m src.features.registry                  # regenerates the two audits

# Models.                                                              ~4 min
python -m src.models.train                       # baselines FIRST, then models  49s
python -m src.models.diagnostics                 # collinearity, ablation, positions  3 min
python -m src.models.report                      # -> reports/model_performance.md

# Business evaluation.                                                 ~6.5 min
python -m src.evaluation.oos                     # out-of-sample prediction panel  36s
python -m src.evaluation.undervaluation          # the §17.1 signal test      3.2 min
python -m src.evaluation.growth_target           # Phase 6b Part B, post-hoc      29s
python -m src.evaluation.opportunity             # the score, and who it can score
python -m src.evaluation.backtest                # brief §29                  1.9 min
python -m src.evaluation.robustness              # brief §34 and §48
python -m src.evaluation.power                   # the detection floor
python -m src.evaluation.coverage                # the first-season gap
python -m src.evaluation.report                  # -> reports/business_evaluation.md

# Product.                                                                 ~10s
python -m src.product.scouting                   # -> reports/scouting_reports.json
python -m src.product.dashboard                  # -> reports/dashboard.html

pytest                                           # 439 tests, ~11s
```

**Total from a cold clone: about 20 minutes**, of which 4 are the install and
3.5 are ASA's rate limit. Raw responses are cached, so a second run skips
acquisition entirely and completes in about eleven.

Run `pytest` **last**. Forty-four of the tests assert properties of built
artefacts and skip cleanly when those do not exist yet, so running it earlier
reports `395 passed, 44 skipped` rather than a failure.

Open the dashboard when it finishes:

```bash
start reports/dashboard.html        # Git Bash on Windows
# explorer.exe reports/dashboard.html   if `start` is unavailable
```

Plotly loads from a CDN, so the two charts need a connection. Every table and
every disclosure is plain HTML and renders offline.

### The ASA-only tier

The tier that runs without the Transfermarkt overlay — a licensing hedge, and a
demonstration that the pipeline stands alone through the analysis.

**It writes to the same paths as the primary build.** Redirect them first or it
overwrites your interim tables, processed panel and reports:

```bash
python - <<'PY'
import yaml
c = yaml.safe_load(open("config/config.overlay_off.yaml", encoding="utf-8"))
c["paths"] |= {"interim": "asa/interim", "processed": "asa/processed",
               "reports": "asa/reports"}
yaml.safe_dump(c, open("asa.yaml", "w", encoding="utf-8"), sort_keys=False)
PY

for m in src.data.build_interim src.data.identity src.data.quality \
         src.features.panel src.features.build_model_frame src.features.registry \
         src.models.train src.evaluation.oos src.evaluation.growth_target \
         src.evaluation.opportunity src.product.scouting src.product.dashboard; do
  python -m $m --config asa.yaml
done
```

About **75 seconds**, reusing the cached raw responses.

**It stops before the dashboard, by design.** Four of the Opportunity Score's
five components need market-value data, so the score is withheld rather than
computed from what survives, and `scouting` and `dashboard` decline to produce a
ranking. Each prints what is missing and what the tier does still produce —
Track 1 end to end, the growth-target comparison, the compensation-residual
signal tests. That refusal is the correct behaviour and is explained in
FINAL_REVIEW §8, instance 4.

All behaviour is driven by [`config/config.yaml`](config/config.yaml).

---

## Design decisions that shape everything downstream

**Salary and market value are stored event-grained, not season-grained.** Every
compensation row carries its MLSPA release date; every valuation carries its
observation date. Collapsing either to a season attribute would make
point-in-time joins impossible and turn leakage control into guesswork. This is
the single most important schema decision in the project.

**The population frame comes from ASA, never from match success.** Defining the
modelling population as "players we could match to Transfermarkt" would condition
it on a future property: being retained in a 2026 snapshot.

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
*feature* is near-complete, 98.7% of rows. The compensation *label* two seasons
on exists only if the player is still in MLS then, and a third are not. That
missingness is exit from the league, an outcome the survivorship analysis
measures, rather than a data gap. It is stated here because "near-complete
coverage" was the phrase that recommended Track 1 in the first place.

**The API truncates silently, so the pipeline asserts against it.** ASA caps any
response at exactly 10,000 rows with no error and no cursor. Every endpoint is
queried season by season, and every response is checked, cached ones included.

**The leakage audit is generated, not maintained.**
[LEAKAGE_AUDIT.md](LEAKAGE_AUDIT.md) and
[DATA_DICTIONARY.md](DATA_DICTIONARY.md) are rendered from a registry beside the
code, and a panel column with no leakage declaration fails the build. An audit
maintained by hand drifts the moment a column is added. A drifted audit is worse
than none, because it reassures a reader about a table that no longer exists.

**A recorded date is not always an event date.** Transfermarkt rounds a large
share of transfers to a transfer-window boundary. `01-01` *opens* a window that
stayed open into late April or later in every season, so it is not knowable on
1 February. `12-31` *closes* a calendar year and MLS contracts run to that date,
so it is. Events whose plausible interval straddles a prediction date get
counted, excluded from both the feature and target sides, and reported.

### Three things that were refused

**The Opportunity Score was not re-weighted after the backtest.** The default
weighting loses to its own strongest component, +0.805 against +0.917. Fixing
that would mean choosing a specification on the only test set the project has,
with five seasons to choose from. Selecting the weighting prospectively from
finished seasons instead returns +0.786, which is no better than leaving it
alone, so the formulations are not distinguishable on this evidence and the
default stands as written.

**The backtest was not re-run at ten or forty players to shrink the detection
floor.** A larger portfolio lowers the floor mechanically by averaging over more
players. Doing it would have turned a statement about this design into a
comparison between designs, and the honest number is the one for the design that
produced the results.

**§17.1 was not rewritten once the power analysis showed its threshold was
below the detection floor.** Three pre-registered PASS verdicts describe effects
this design could not resolve. The verdicts stand, the floor is reported beside
each of them, and METHODOLOGY §22 explains the flaw. Tightening a criterion after
seeing which results it admits is the failure the phase-gate structure exists to
prevent, and it would have made the project look more rigorous, not less.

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
| `reports/business_evaluation.md` | Generated: the backtest, the signal tests, the Opportunity Score, the stability checks, and the detection floor |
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
