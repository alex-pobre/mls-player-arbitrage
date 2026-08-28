# PHASE 3 REVIEW — Panel Construction, Leakage Audit & Feature Registry

**Status: Phase 3 complete — awaiting Phase 3 gate review**
Date: **2026-08-27** · Snapshot (`as_of_date`): **2026-08-26**

Every figure here is produced by committed code. Regeneration commands are in
§2. Nothing is illustrative.

---

## 1. What was completed

### 1.1 The seven gate items

| # | Item | Outcome |
| --- | --- | --- |
| **1 & 7** | Validate the prediction-date convention; decide window-boundary dating | Validated against four calendars; holds everywhere except 2015 valuation staleness. `01-01` ruled **not** knowable at 1 February, `12-31` ruled knowable, with data corroborating the asymmetry. §3.1–3.2 |
| **2** | Multi-club seasons | `multi_club_season` carried as a feature; rows kept; excluded from team-adjusted features via an explicit column Phase 4 inherits. Minutes-weighting rejected and the reason recorded. §3.3 |
| **3** | Sampled identity review | 40 of 73 non-exact matches adjudicated by hand. **17.5%** error rate, concentrated: 8.6% / 75% / 100% across the three tiers. Rejections applied to the artifact. §3.4 |
| **4** | Salary→market-value contamination | Tested on Track 1 as instructed. Result runs *opposite* to the naive hypothesis; a ceiling is established instead. Carried into `EXECUTIVE_SUMMARY.md` and `MODEL_CARD.md`, not `METHODOLOGY.md` alone. §3.5 |
| **5** | Fix the `u22_eligible` contradiction | Rebuilt from age + first-observed-MLS-season, both backward-looking. `is_high_earner_estimated` derived from the published Maximum Salary Budget Charge and validated in both directions. §3.6 |
| **6** | Scope league strength honestly | Performance-based estimation shown **infeasible** — 0 of 1,687 crossing players have performance on the other side. The label fallback shown to be self-confirming. No coefficient published. §3.7 |

### 1.2 Phase 3 deliverables from the implementation plan

| Deliverable | Result |
| --- | --- |
| `prediction_points` at 1 Feb of T+1 | 7,495 rows × 47 columns; 5,515 in population |
| As-of joins for salary and market value | Both, with observation date and staleness on every row |
| Missingness analysis (brief §12) | `reports/missingness.md`, including the minutes-threshold sweep |
| `LEAKAGE_AUDIT.md` (§25) | **Generated** from the registry; drift fails the build |
| Monetary-feature audit (§20) | Generated, all nine required fields per variable |
| Feature registry (§43) | 47 declarations; coverage guard enforced by test |
| `DATA_DICTIONARY.md` (§44) | Generated from the same registry |
| Critical test: a T+1 value cannot enter features at T | Asserted on the real panel, four ways |

---

## 2. Files created

```
src/features/pit.py                       prediction dates, as-of joins with
                                          provenance, event intervals
src/features/panel.py                     the prediction_points panel
src/features/roster_status.py             u22 / high-earner derivation + validation
src/features/registry.py                  47 declarations; renders both audits
src/features/validate_prediction_date.py  the four-calendar validation
src/features/missingness.py               brief §12 + the threshold sweep
src/features/league_strength_scope.py     brief §15 feasibility
src/features/salary_contamination.py      brief §32 diagnostic
src/data/identity_review.py               packet, seeded sample, Wilson scoring

data/external/identity_review_adjudications.csv   version-controlled: a human
                                                  produced these, so they are an
                                                  input, not a rebuildable output

tests/test_pit.py                         25 tests
tests/test_panel.py                       18 tests
tests/test_analysis_modules.py            20 tests
tests/test_pipeline_outputs.py            +13 integration tests (32 total)

METHODOLOGY.md        methodology of record; Phase 4+ sections explicitly empty
MODEL_CARD.md         written before the model, deliberately
EXECUTIVE_SUMMARY.md  findings so far; results sections marked Pending
LEAKAGE_AUDIT.md      generated
DATA_DICTIONARY.md    generated
DISCOVERY.md §0.2     one correction, six resolutions

reports/prediction_date_validation.{md,json}
reports/identity_review.{md,json}
reports/missingness.{md,json}
reports/league_strength_scope.{md,json}
reports/salary_contamination.{md,json}
```

Reproduction, in order:

```
python -m src.data.acquire_asa
python -m src.data.acquire_transfermarkt
python -m src.data.build_interim
python -m src.data.identity
python -m src.data.identity_review
python -m src.data.identity            # re-run to apply the verdicts
python -m src.data.survivorship
python -m src.data.quality
python -m src.data.verify_mlspa
python -m src.features.panel
python -m src.features.validate_prediction_date
python -m src.features.missingness
python -m src.features.league_strength_scope
python -m src.features.salary_contamination
python -m src.features.registry
pytest
```

---

## 3. Results observed

### 3.1 The prediction-date convention holds — with one named exception

Four independent calendars, per season
(`reports/prediction_date_validation.md`).

| Calendar | Verdict |
| --- | --- |
| MLSPA compensation releases | **Holds in all 11 seasons.** The final release for season T precedes 1 Feb T+1 by 62–152 days. |
| Transfermarkt valuation batches | **Holds from 2016** (median staleness 45–85 days). **Fails in 2015**: median 337 days, largest batch within 180 days covers 2 players. |
| MLS Primary Transfer Window | **Holds in every sourced season.** 1 Feb sits before the window opens in 2017–2022 and 1–6 days inside it in 2023–2026. A club could still act in every case. |
| Window-boundary transfer dating | Resolved — see §3.2. |

The window calendar is the finding that turns the convention from plausible into
justified. It was sourced year by year, and the two seasons that would have
broken it did not: the COVID-amended 2021 window (moved to 10 March) opens
*later*, not earlier, and the 2023–2026 shift to a late-January opening leaves
1 February one to six days inside a window that runs to late March or April.

**2015 is handled per season rather than averaged away.** It does not bind the
primary Track 2 window, which starts at T = 2021 for coverage reasons, but a
2015 sensitivity arm would be reading year-old valuations and must say so.

2016's primary window could not be sourced and is marked
`confidence: inferred`, falling back to the widest observed close — conservative
by construction, since a wider window can only move an event from `known` to
`ambiguous`.

### 3.2 `01-01` and `12-31` are not the same kind of date

This is the item the Phase 2 review left open, and the data answers it rather
than a convention being asserted.

`01-01` **opens** the MLS Primary Transfer Window, which stayed open into late
April or later in every season on record. A transfer stamped `01-01` of year Y
could have occurred in early January or in late April, so at a 1 February
prediction date **neither "known" nor "future" is defensible**.

`12-31` **closes** a calendar year. MLS player contracts run to 31 December, so
the stamp marks a departure whose effective date is that day — knowable one
month later.

The data corroborates the split rather than merely permitting it:

| Stamp | MLS outbound moves | With a fee | Reading |
| --- | ---: | ---: | --- |
| `12-31` | 145 | **0** | Contract expiries and free departures |
| `06-30` | 29 | **0** | Mid-year boundary marker |
| `01-01` | 114 | **32 (28%)** | Real negotiated sales, at close to the 26% rate among day-precision moves |

Every transfer is expanded into `[event_earliest, event_latest]` and classified
against each prediction date. Ambiguous events are counted and excluded from
both the feature and target sides. **Cost measured: 1–19 MLS outbound moves per
prediction date, 0–8 of them fee-bearing.**

### 3.3 Multi-club seasons — decided and recorded

200 rows in the panel. `multi_club_season` is carried as a feature, the rows
stay, and an explicit `exclude_from_team_adjusted` column excludes them from
team-adjusted features specifically — a contract Phase 4 inherits rather than a
note it might miss.

Minutes-weighting was rejected because ASA does not publish the per-club minutes
split. Any weighting would be a fabricated number wearing the costume of a
measured one. Dropping the rows was rejected because mid-season movers are not a
random subset — they are disproportionately players whose situation changed,
which is the population a recruitment tool cares about.

### 3.4 The identity map has a measured error rate, and it is not uniform

40 of the 73 non-exact matches were adjudicated by hand, with per-verdict
evidence recorded in `data/external/identity_review_adjudications.csv`. Three
uncertain pairs were checked against external sources rather than guessed —
Daniel Alonso Aceves Patiño, Carlos Emiro Garcés Torres, and Mamadou Ibra Mbacke
Fall, whose shirt reads *Mbacke*, which is what Transfermarkt records.

| Tier | In population | Reviewed | Wrong | Error rate | 95% Wilson |
| --- | ---: | ---: | ---: | ---: | --- |
| `name_only_unique` | 2 | 1 | 1 | 100% | 21–100% |
| `fuzzy_name_dob` | 8 | 4 | 3 | 75% | 30–95% |
| `token_name_dob` | 63 | 35 | 3 | 8.6% | 3–22% |

Pooled 17.5%, but the pooled number hides the finding. **Every wrong token match
shared only a *given* name** — David Mateos/David Luiz, Jordy Delem/Jordy Kamba
Kalonga, Jeffrey Gal/Jeffrey Ket — while all 32 correct ones shared a surname.
The fuzzy failures come from the similarity function itself: single-letter
initials and prefix matching score "a j cochran"/"junior alonso" and "marc
pelosi"/"marcao" at 1.000.

Three quantities are kept apart: **69.8% as matched** (observed), **69.4% after
rejections were applied** (observed), **69.1% [68.8%, 69.3%]** after subtracting
the errors expected to remain in the 33 unreviewed rows (estimated, and labelled
so). Propagation is stratified, because the sample was.

### 3.5 Salary contamination — the result runs the other way

Track 1's compensation target is untouched by Transfermarkt valuers; Track 2's
market value is set by them. On held-out seasons:

| Track | Partial ρ (salary, target \| performance) | Incremental R² |
| --- | ---: | ---: |
| Track 1 — compensation (clean) | 0.73 | 0.350 |
| Track 2 — market value (contaminated) | 0.40 | 0.087 |

If salary predicted market value mainly because valuers read the public salary
guide, its contribution should be *largest* on the market-value target. It is 4×
larger on the compensation target instead.

That relocates the problem rather than dissolving it — compensation is
mechanically autocorrelated through contracts and options, so the clean arm is
dirty in a different way and the ratio between arms cannot be read as a
contamination share. What the pair establishes is a **ceiling**: salary adds
0.087 R² over performance on the market-value target *in total*, too modest for
a strong §32 claim in either direction.

The Phase 5 test is pre-registered in the report before any modelling result is
visible. The report's interpretation text is *derived from the numbers*, so a
rerun on changed data cannot leave prose standing that the data contradicts.

### 3.6 Both roster proxies rebuilt on observable inputs

**The `u22_eligible` contradiction was real.** DISCOVERY.md §6 proposed deriving
it from "age + contract timing" while the same document banned
`contract_expiration_date` (§7.1) and stated contract history is unavailable
(§6). Rebuilt from age plus first-observed-MLS-season, both backward-looking;
the banned field is ASA's *forward-looking* career list, which is a different
object.

A test caught a genuine bug during this work: the rule says "22 years old or
younger in the League Year", which is *completed* years. Testing fractional age
against 22 excludes everyone born before 31 December of the qualifying year.
Flagged player-seasons moved 348 → 505 after the fix.

**`is_high_earner_estimated`** is derived from the published Maximum Salary
Budget Charge, transcribed per season with a named source and never
interpolated. Validated in both directions:

| Check | Result | What it establishes |
| --- | --- | --- |
| Recall on 20 hand-checked Designated Players | **100%** | The flag fires when it should |
| Club-seasons above the 3-DP limit | **236 of 277 (85%)**, max 11 | What it actually measures |

The second number is the one that matters. TAM buys budget charges down, so this
is a **compensation tier, not a DP proxy** — which is why the field is named
`high_earner`. Reporting the 85% is what keeps `_estimated` from being
decorative.

14 player-seasons are flagged both U22-eligible and high-earning (Almada,
Brenner, Talles Magno, Facundo Torres). Not an error: the visible boundary
between the U22 Initiative and the Young DP mechanism.

### 3.7 League strength — infeasible, and the fallback is worse than thin

Of **1,036** panel players who arrived from outside MLS and **651** who left,
**zero** have performance observed on the other side. Every performance source
is MLS-scoped. The overlap the brief's preferred estimator requires is empty by
construction.

The fallback — stratifying by counterpart league label — fails for a subtler
reason worth stating: the CC0 club table covers **31 first-tier competitions and
nothing else**, so 50.7% of inbound and 37.5% of outbound moves have no label,
and *which* moves lose their label is decided by league standing itself. Any
ordering estimated from the survivors would partly be an artefact of the
source's coverage choices. Two further defects: the label is a present-day
snapshot with no dated club-to-competition table, and 69% of clubs carry the
latest `last_season` — the same pruning signature Phase 2 found in the player
table.

**No league-strength coefficient will be published.** What §35 can still support
is written out explicitly, along with what it cannot.

### 3.8 Missingness, and the threshold settled

Informative missingness confirmed on the panel: players with no valuation at the
prediction date are older (28.2 vs 27.1), play less (1,521 vs 1,891 minutes) and
earn less than half as much ($201,614 vs $443,750).

Target-side missingness is analysed as an outcome rather than dropped. Only
**66.2%** of T+2 and **52.7%** of T+3 prediction points whose horizon has been
reached have an observable compensation outcome; those who lose one are two
years older with roughly 500 fewer minutes. Losing the outcome means leaving
MLS, which is an outcome.

The Phase 1 placeholder threshold is now evidenced. Swept 0–1,800 minutes:
dropping to 270 adds 661 rows that are both less observed *and* less likely to
have a future outcome; raising to 900 buys ~2pp of coverage for 17% of the panel
and discards exactly the squad players a recruitment tool exists to look at.
**≥500 stays, as a choice rather than a default.**

### 3.9 Point-in-time coverage is higher than Phase 2 reported

| Season | Phase 2 ("valued during year T") | Phase 3 (as-of the prediction date) |
| --- | ---: | ---: |
| 2021 | 70.4% | 70.4% |
| 2023 | 80.7% | 80.7% |
| 2024 | 78.8% | **87.3%** |
| 2025 | 87.5% | **92.4%** |

Carry-forward raises coverage because a club really would have had a valuation
on file. That is a gain in realism, not in information — which is exactly why
`mv_staleness_days` ships beside it, and why 9.7% of 2024's valuations being
over a year old is reported rather than absorbed.

---

## 4. The ASA-only tier still works — after two fixes

Verified by running all nine stages against `config.overlay_off.yaml` with the
data layers redirected. It failed, twice, and both were real:

1. **`missingness` crashed** (`TypeError: NoneType.__format__`). With no
   valuations every Transfermarkt-derived figure is null and the renderer
   formatted them unconditionally. Fixed; section 5 now explains its own absence
   rather than printing an empty table.
2. **`registry` wrote to the repository root under a redirected config**,
   because it derived the root as `processed/../..`. The ASA-only run therefore
   overwrote the primary build's audit documents. Content happened to be
   identical this time; it would not be once the tiers diverge. Fixed to resolve
   the root from the package.

Both now pass. The tier produces a complete panel, prediction-date validation,
missingness report and both audits, with overlay-dependent sections reporting
their absence. Three tests pin the behaviour.

**This is the value of running the condition rather than assuming it survived.**

---

## 5. Assumptions made

- **A window-boundary `12-31` is treated as an exact date.** Justified by MLS
  contracts running to 31 December and by 0 of 145 such moves carrying a fee,
  but it remains an interpretation of a Transfermarkt convention rather than a
  documented one.
- **`first_observed_mls_season` approximates "first MLS contract".** A player who
  signed but never played is missed. For the U22 flag the exposure is small: a
  player aged ≤22 in 2021 was ≤14 in 2013, ASA's floor.
- **The 20 hand-checked Designated Players are a convenience sample**, weighted
  toward well-known signings. 100% recall on them establishes that the flag
  fires on unambiguous DPs, not that it has no false negatives among marginal
  ones.
- **The identity sample is 40 of 73** at 55% coverage. The tier-level intervals
  are wide (the fuzzy tier's is 30–95%) and are reported as such.
- **The contamination diagnostic uses six raw performance controls**, not the
  Phase 4 feature set. A richer control set could shrink salary's apparent
  increment on both tracks.
- **2016's transfer-window dates could not be sourced.** The conservative
  fallback applies.

---

## 6. Unresolved issues and risks

1. **The fuzzy and name-only matching tiers should probably not be
   auto-accepted.** They contribute 10 players — 0.5pp of match rate — and an
   estimated 8 of them are wrong. Requiring T2's shared token to be a *surname*
   would additionally have caught all three bad token matches. **These are
   matcher-policy changes and are recommended, not made unilaterally. A decision
   is wanted at this gate.**
2. **Track 2 still has three cohorts at T+3.** Unchanged from Phase 2 and
   unchangeable. The T+2-as-primary recommendation stands.
3. **The 2020 season remains atypical on several axes at once** — COVID-
   shortened, a single December MLSPA release, 466 qualifying players. Phase 3
   adds a fourth: it is the only season with no in-season compensation
   observation at all. Recommend a documented sensitivity arm.
4. **2015 valuation staleness (337 days)** is documented but not yet acted on.
   If a 2015 Track 2 arm is ever run, the report must say the features are
   year-old valuations.
5. **`is_high_earner_estimated` over-identifies by roughly 3× at club level.**
   Usable as a compensation tier; unusable as a DP indicator. Phase 4 must not
   quietly promote it.
6. **The salary-contamination question is bounded, not answered.** Both arms are
   confounded in opposite directions. The Phase 5 test is pre-registered; the
   honest output is a range, not a point.
7. **Every Phase 4 feature will need a registry entry.** The coverage guard
   fails the build until it has one. This is intended, and it will be felt.

---

## 7. Acceptance criteria

| Criterion | Status |
| --- | --- |
| `prediction_points` at an explicit prediction date | ✅ 7,495 × 47, 1 Feb of T+1 |
| Prediction-date convention validated, not assumed | ✅ four calendars, per season, one exception named |
| Window-boundary dating decided and justified | ✅ asymmetric rule, corroborated by fee rates |
| As-of joins for salary and market value | ✅ with observation date and staleness |
| Critical test: a T+1 value cannot reach features at T | ✅ asserted four ways on the real panel |
| Missingness analysis (brief §12) | ✅ by season, position, club; informative missingness confirmed |
| Target-side missingness analysed as an outcome | ✅ §3.8 |
| `LEAKAGE_AUDIT.md` (§25) | ✅ generated; drift fails the build |
| Monetary-feature audit (§20) | ✅ all nine fields per variable |
| Feature registry (§43) | ✅ 47 entries, coverage guard tested |
| `DATA_DICTIONARY.md` (§44) | ✅ generated from the same registry |
| Multi-club decision documented | ✅ with alternatives and why they were rejected |
| Roster proxies derived from observable fields only | ✅ contradiction resolved, both validated |
| Identity error rate measured | ✅ 17.5%, stratified, rejections applied |
| League-strength scope stated honestly | ✅ infeasible; no coefficient invented |
| Contamination stated in more than METHODOLOGY.md | ✅ EXECUTIVE_SUMMARY.md, MODEL_CARD.md, README.md |
| ASA-only tier still runs end to end | ✅ after two real fixes |
| No modelling or feature engineering | ✅ scope held |
| Tests | ✅ **178 passing** |

**Phase 3 meets its acceptance criteria.**

---

## 8. Gate question: *"Can we state exactly what the model knew at each historical prediction date?"*

**Data engineer.** Yes, and the mechanism is better than a promise. Every
monetary value carries its own observation date and a staleness in days, so the
claim is inspectable row by row rather than asserted in a document. The part I
would point at in a review is that the leakage audit is *generated* — a panel
column with no declaration fails the build, so the audit cannot drift from the
table it describes. Running the ASA-only tier found two real bugs, which is the
argument for running conditions instead of assuming they survived.

**Data scientist.** Yes, and the honest answer to the follow-up question is more
interesting than the headline. The convention was validated rather than adopted,
and the one season where it fails is named with a number rather than smoothed
into a mean. The window-boundary decision is the one I would have expected to be
waved through; instead it is asymmetric, argued from the mechanism, and
corroborated by an independent signal — 0 of 145 `12-31` moves carrying a fee
against 32 of 114 on `01-01`. The contamination test producing the opposite
result to the hypothesis, and being reported that way with a ceiling instead of
a comfortable narrative, is the sort of thing that makes me trust the rest.

**Sporting director.** Mostly, and I appreciate being told what the numbers
cannot do. I now know that "high earner" is not "Designated Player" — 85% of
club-seasons break the three-DP limit under that flag — and that nobody is going
to hand me a league-strength multiplier they cannot defend. What I would still
press on: the market-value view rests on three cohorts, and I want that repeated
to me every time I see a Track 2 ranking, not buried in an appendix.

**Hiring manager.** The two things that stand out are the ones where the work
went against its own convenience. Hand-adjudicating 40 identity matches and
finding 17.5% wrong makes the project's headline number *worse*; publishing the
tier breakdown makes it worse still, and more useful. Measuring the
over-identification rate of a proxy that already passed its recall check is the
same instinct. Discovering that a documented derivation was internally
impossible, and rebuilding it rather than quietly reaching for the banned field,
is the behaviour that separates a candidate who follows a spec from one who
reads it.

---

**STOP — Phase 3 complete. Awaiting review before beginning Phase 4
(features and targets).**
