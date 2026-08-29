# DISCOVERY.md — Phase 1

**MLS Player Arbitrage · Discovery findings and proposed architecture**

Date of investigation: **2026-08-26**
Status: **Phase 1 gate passed (approved with conditions). Amended during Phase 2
(§0.1), Phase 3 (§0.2) and Phase 4 (§0.3).**

Every empirical figure in this document is *observed*, produced by
`scripts/discovery/probe_sources.py`. Nothing here is estimated from memory or
assumed. Re-run with:

```
python scripts/discovery/probe_sources.py --workdir <scratch-dir>
```

Full source register: **[DATA_SOURCES.md](DATA_SOURCES.md)**.

---

## 0.1 Corrections issued during Phase 2

Two Phase 1 findings turned out to be wrong once the pipeline touched the real
data at full volume. Both are recorded here as corrections rather than quietly
edited into the text above, because the second one changes a feasibility
conclusion.

### Correction 1 — the ASA grain is `player × season`, not `player × season × team`

**What Phase 1 said.** §3.3 modelled `player_seasons` at player × season × club
and the probe deduplicated on `(player_id, season, team_id)`.

**What is actually true.** ASA aggregates a player's *entire* season into one
row even when he played for several clubs, and `team_id` becomes a **JSON list**
in those rows. Observed: 29 of 828 rows in 2023, **253 player-seasons across
2013–2026**. The dedup key in the Phase 1 probe silently worked only because
`drop_duplicates` never saw the list column; in the pipeline it raised
`TypeError: unhashable type: 'list'`, which is how this was found.

**Why it matters beyond parsing.** For a multi-club season the performance
totals are **pooled across clubs**. The player's output cannot be attributed to
one team environment, so the contextual adjustment the brief requires (§14) and
any team-strength feature must handle these rows deliberately rather than
joining them to a single club.

**How it is handled.** `_normalize_team_id` emits `team_ids` (always populated),
`n_teams`, `multi_club_season`, and leaves `team_id` **NULL** when the season
spans more than one club. Taking the first element would have invented an
attribution — the list order is not documented as chronological. Covered by
`DQ-005` and seven tests in `tests/test_build_interim.py`.

### Correction 2 — market-value coverage was measured against the wrong denominator

**What Phase 1 said.** Coverage of 14% (2015) rising to >100% (2024+), and
therefore feature years `T ≥ 2020` at a ≥70% coverage bar.

**What was wrong.** The probe divided *"Transfermarkt-valued players at MLS
clubs"* by *"ASA players with ≥500 minutes"* — a ratio of two different
populations, which is why it exceeded 100%. It never measured what matters.

**What is actually true.** Measuring the meaningful quantity — the share of the
ASA ≥500-minute population that is both matched to Transfermarkt **and** holds a
valuation observed that year:

| Season | Phase 1 (wrong denominator) | Phase 2 (measured correctly) |
| --- | ---: | ---: |
| 2015 | 14% | 28.1% |
| 2018 | 41% | 49.1% |
| 2019 | 48% | 59.6% |
| 2020 | 71% | **64.4%** |
| 2021 | 71% | **70.4%** |
| 2022 | 83% | 73.7% |
| 2023 | 92% | 80.7% |
| 2024 | >100% | 78.8% |
| 2025 | >100% | 87.5% |

Early years are *better* than reported; the years that decide the modelling
window are *worse*.

**Consequence — the ≥70% bar now starts at 2021, not 2020.** See §5.1 for what
that costs Track 2.

---

## 0.2 Corrections and resolutions issued during Phase 3

Recorded here rather than edited into the text below, for the same reason as
§0.1: a discovery document that quietly matches later findings cannot be checked
against them.

### Correction 3 — §6's `u22_eligible` derivation was self-contradictory

**What Phase 1 said.** §6 proposed deriving `u22_eligible` from *"age + contract
timing"* as a clearly-labelled proxy.

**What is wrong with it.** §6 itself states that contract length and expiry
history are unavailable, and §7.1 bans `contract_expiration_date` outright as a
present-day snapshot. The proposal therefore asked for a field derived from an
input the same document had already ruled out twice. It would have been noticed
only when someone tried to build it — or, worse, satisfied by quietly reaching
for the banned field.

**How it is resolved.** Rebuilt in `src/features/roster_status.py` from inputs
that exist and are dated:

```
season ≥ 2021                                       (the Initiative's first season)
AND completed age at 31 December of the season ≤ 22
AND season == the player's first observed MLS season
```

The published rule's *first MLS contract* condition is approximated by the
player's first appearance in the ASA performance data. That is
**backward-looking**, and therefore legitimate; the field §7.2 bans is ASA's
**forward-looking** career-season list, which is a different object and is
dropped at the interim boundary.

**What is lost, stated rather than hidden.** This is *eligibility*, not
occupancy — whether a club actually used a U22 slot is unobservable. A player
who signed an MLS contract but never played is missed. 14 player-seasons are
flagged both U22-eligible and high-earning, which is the boundary between the
U22 and Young DP mechanisms rather than an error.

`comp_above_max_budget_charge_estimated` was held to the same standard: derived from the
season's **published Maximum Salary Budget Charge**, transcribed with a named
source per season and never interpolated, then validated in both directions —
100% recall on 20 hand-checked Designated Players, and 85% of club-seasons
exceeding the three-DP limit. The second number is the one that matters: it
proves the flag is a compensation tier, not a DP proxy.

### Resolution 1 — §3.4's prediction-date convention holds, with one exception

§3.4 proposed 1 February of T+1 and §13 listed it among the unvalidated
assumptions. Phase 3 tested it against four independent calendars
(`reports/prediction_date_validation.md`).

It holds on the MLSPA release calendar in all eleven panel seasons, and it lands
at or immediately before the opening of the MLS Primary Transfer Window in every
sourced season — which is what makes it a recruitment decision point rather than
an arbitrary cutoff.

**It fails in 2015 on the Transfermarkt batch calendar.** The most recent
valuation before 2016-02-01 is a median **337 days** old, against 45–85 days in
every subsequent season. Handled per season rather than averaged into a
reassuring mean: it does not bind the primary Track 2 window, which starts at
T = 2021 for coverage reasons, but a 2015 sensitivity arm would be reading
year-old valuations and must say so.

### Resolution 2 — §7.3's window-boundary dating, decided

§7.3 identified future-dated placeholder rows; Phase 2 declined to quarantine
the *pattern* and flagged 19.7% of transfers `date_precision = window_boundary`
instead, leaving the point-in-time question open. Phase 3 decides it.

**`01-01` and `12-31` are not the same kind of date.** `01-01` *opens* a window
that stayed open into late April or later in every season on record, so a
transfer stamped `01-01` of year Y is **not** knowable on 1 February of Y.
`12-31` *closes* a calendar year, and MLS contracts run to that date, so it
**is**.

The data corroborates rather than merely permits the split: of 145 MLS outbound
moves stamped `12-31`, **zero** carry a fee — the signature of contract expiries
— while 32 of 114 stamped `01-01` do (28%, against 26% among day-precision
moves). Those are real negotiated sales, which is exactly why they cannot be
waved through.

Events whose plausible interval straddles a prediction date are classified
`ambiguous`, counted, and excluded from both the feature and target sides.
**Cost measured: 1–19 MLS outbound moves per prediction date, 0–8 of them
fee-bearing.**

### Resolution 3 — §10.2's matching tiers are not equally reliable

§10.2 reported a 69.2% auto-resolution rate (69.8% as built) without an error
rate attached. A hand-adjudicated sample of 40 of the 73 non-exact matches
(`reports/identity_review.md`) found 7 wrong. The pooled 17.5% that produced was
reported at the Phase 3 gate and is **superseded**: it conceals the finding and
should not be quoted. The rate is per tier, and the tiers below are the Phase 4
ones — T2 split in two once the shape of its failures was clear.

| Tier | Merged | Candidates | Decided | Error rate |
| --- | :---: | ---: | ---: | ---: |
| `name_only_unique` (T4) | no | 2 | 1 | 100% |
| `fuzzy_name_dob` (T3) | no | 8 | 4 | 75% |
| `given_name_only_dob` (T2b) | no | 16 | 5 | 60% |
| `token_name_dob` (T2, surname) | yes | 42 | 25 | **0%** |
| `name_order_dob` (T1b) | yes | 5 | 5 | **0%** |

Every wrong T2 match shared only a **given** name; all 32 correct ones shared a
surname. The T3 failures come from `name_similarity` itself — single-letter
initials and prefix matching score "a j cochran"/"junior alonso" and "marc
pelosi"/"marcao" at 1.000.

**Resolved at the Phase 3 gate, implemented in Phase 4.** T3 and T4 no longer
merge; T2 requires a shared surname. Rejections are applied to the artifact, not
merely reported, and a `correct` verdict now promotes a withheld proposal. Match
rate: **69.8% under the old policy → 68.4% under the new one → 68.6% after human
verdicts,** all recomputed by `identity_review.py` rather than quoted. See
METHODOLOGY.md §8.

### Resolution 4 — §6's league-strength gap is larger than recorded

§6 lists no league-strength gap; brief §15 assumed one could be estimated from
performance before and after transfers. Phase 3 measured the input that
estimator needs: of **1,036** panel players who arrived from outside MLS and
**651** who left, **zero** have performance observed on the other side. The
overlap is empty by construction.

The obvious fallback — stratifying by the counterpart's league label — fails for
a subtler reason worth recording. The CC0 club table covers **31 first-tier
competitions and nothing else**, so 50.7% of inbound moves have no origin label,
and *which* moves lose their label is decided by league standing itself. Any
ordering estimated from the survivors would partly be an artefact of the
source's coverage choices.

**No league-strength coefficient will be published.** Full scoping in
`reports/league_strength_scope.md`.

### Resolution 5 — §8.2's salary→market-value hazard, measured

§8.2 flagged that MLS salaries are public and Transfermarkt's valuers can read
them, contaminating brief §32. Phase 3 tested it by comparing a clean target
(compensation, which valuers do not set) against a contaminated one (market
value, which they do).

On held-out seasons the result runs **opposite** to the naive contamination
story: salary's partial correlation after controlling for performance is 0.73 on
the clean track against 0.40 on the contaminated one. That relocates the problem
to compensation's mechanical persistence rather than dissolving it — but it does
establish a ceiling. Salary adds **0.087 R²** over performance on the
market-value target in total, which is too modest to carry a strong §32 claim
either way. The Phase 5 test is pre-registered in
`reports/salary_contamination.md` before any modelling result is visible, and
the limitation is carried into `MODEL_CARD.md` and `EXECUTIVE_SUMMARY.md`, not
`METHODOLOGY.md` alone.

### Resolution 6 — §13's ≥500-minute assumption, settled empirically

§13 recorded the threshold as *"chosen for discovery measurement; the real
threshold should be set empirically in Phase 3"*. Swept 0–1,800 minutes
(`reports/missingness.md`). Dropping to 270 adds 661 rows that are both less
observed and less likely to have a future outcome; raising to 900 buys ~2pp of
market-value coverage for 17% of the panel and discards the squad players a
recruitment tool exists to look at. **≥500 stays, now as an evidenced choice.**

---

## 0.3 Corrections and resolutions issued during Phase 4

Recorded in the same form as §0.1: what the earlier document said, what is
actually true, why it matters beyond the number, and how it is handled. Two of
the entries below correct Phase 4's own work rather than Phase 1's, which is the
point of writing them here — a phase that only records other phases' mistakes is
not auditing itself.

### Correction 4 — the transfer target was defined only over players who had transferred

**What Phase 4 built.** `targets.transfer_targets` walked each prediction point,
looked the player up in the Transfermarkt transfers table, and — finding no rows
— recorded the label as NULL, alongside the genuinely unobservable case of a
player with no Transfermarkt record at all.

**What is actually true.** A matched player with no rows in the transfers table
is a player who **did not transfer**. His label is `False`. Treating him as
unobserved conditions the label on the outcome: the target then exists only for
players who moved at some point in their career, which is the same class of
mistake as defining the population by match success (§7.8) — and the project had
already refused that one twice.

**Why it matters beyond the number.** The dropped rows are not a random 37%. A
player with no transfer history is disproportionately homegrown or academy —
precisely the group least likely to be sold abroad. The exclusion removed the
likeliest negatives, so every base rate was inflated by a selection effect
pointing in a single direction.

| Quantity | As first built | Corrected |
| --- | ---: | ---: |
| Matched rows with a T+2 label | 1,720 | **2,732** (+59%) |
| `target_any_fee_transfer_t2` positive rate | 24.7% | **15.6%** |
| `target_significant_transfer_t2` positive rate | 11.2% | **7.1%** |
| Label coverage where the horizon has arrived | 40.0% | **63.5%** |

**How it is handled.** A matched player with no transfer rows is labelled
`False`; only an unmatched player stays NULL, because only he genuinely cannot
be observed moving. Three tests in `tests/test_model_frame.py` pin all three
cases. **Every power verdict in Resolution 7 survives the correction** — the
recovered rows are all negatives, so the positive counts are unchanged and the
AUC intervals narrow slightly. Conclusions holding under a 59% change in the
denominator is worth more than the conclusions were on their own.

**The residual risk is the mirror image, and is smaller.** If the CC0
redistribution omits a move that happened, that row is now a false negative —
a measurement error rather than a selection effect. It is the one assumption in
`targets.py` the data cannot check, and it is stated as such in the module.

### Correction 5 — §9.2 chose a threshold on pooled *n*, which is the wrong diagnostic

**What Phase 1 said.** §9.2 ranked three options and put first: *"Set the
threshold from the observed distribution (median €675k, p90 €6.0m) — **€1m gives
n=156**, workable if still modest."*

**What is wrong with it.** Pooled *n* is not what a temporal validation consumes.
Rolling-origin folds do, and a pooled count says nothing about how the positives
are **distributed across them**. €1m does give a comparable count here — n=193 on
the in-window population, more than the 156 Phase 1 estimated — and it still
fails 3 of 5 folds, because the early folds hold 18 positives while the late ones
hold many times that. A threshold can look workable in aggregate and be
unusable in every fold the model is actually scored on.

**Why it matters beyond this threshold.** The same reasoning would have accepted
€2m (n=132, 1/5 folds) on the grounds that it is "only slightly smaller". Any
future sample-size judgement in this project has to be made per fold; §9.4's
warning about thin folds was recorded and then not applied to the one decision
it bore on most directly.

**A second error in the same sentence.** The €675k median and €6.0m p90 were
computed over *all* transfers involving these players, including moves between
two foreign clubs before or after their MLS spell. The relevant population is
moves **wholly inside a prediction window**, where the median largest fee is
**€790k** and p90 is **€6.8m**. A threshold justified against the global
distribution is justified against a different market.

**How it is handled.** `src/features/target_power.py` reports positives,
fold-passing counts and supported predictors **per fold**, for five candidate
thresholds, and was run *before* the threshold was chosen. Running it afterwards
would have made it a justification rather than a test. Its output sets
`targets.significant_transfer_threshold_eur` and the verdict recorded beside it.

### Resolution 7 — §9.2's transfer threshold, decided by that check

Method: Hanley–McNeil's AUC variance at a reference AUC of 0.70, per
rolling-origin test fold, with the ten-events-per-predictor rule bounding the
training side (`reports/transfer_target_power.md`). Figures below are
post-Correction-4.

| Threshold | Positives | Folds passing | Worst fold | Predictors supported | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| any fee > 0 | 425 | 5/5 | 39 | 5 | **PASS** |
| €500k | 264 | 3/5 | 24 | 2 | MARGINAL |
| €1m | 193 | 2/5 | 18 | 2 | MARGINAL |
| €2m | 132 | 1/5 | 8 | 1 | MARGINAL |
| €5m | 70 | 0/5 | 4 | 0 | **FAIL** |

**§9.2's option 1 (€1m) is demoted to a secondary**, reported only with its
MARGINAL verdict attached. **Option 2 becomes primary**:
`target_any_fee_transfer_t2`, the only variant every fold supports.

**§9.2's option 3 is exercised for €5m: it fails, and that is reported.**
Prediction 4 of §0 was correct — roughly four events a season cannot support a
calibrated classifier, and none will be published.

### Correction 6 — §9.3's "near-complete coverage" describes Track 1's features, not its labels

§9.3 recommended Track 1 partly on *"near-complete coverage"*. That is true of
the feature side: 98.7% of panel rows carry a compensation observation. It is
not true of the target side. A compensation figure for season T+2 exists only if
the player is still in MLS in T+2, so:

| Track 1 target | Coverage where the horizon has arrived |
| --- | ---: |
| `target_log_comp_t2` | **66.2%** of 4,302 rows |
| `target_log_comp_t3` | **52.7%** of 3,700 rows |

The missing third is exit from the league — an outcome §46's survivorship work
already measures, not a data gap, and not something to be imputed. Track 1
remains the better-powered of the two tracks (Track 2's T+2 label coverage is
49.1%); it is not the near-complete one, and the phrase should not be repeated.

### Resolution 8 — §6's roster proxy renamed so it cannot be promoted

`is_high_earner_estimated` became `comp_above_max_budget_charge_estimated`. The
old name was accurate and still too easy to promote in a sentence: "high earner"
invites a reader to supply the league's own word for one, and an `_estimated`
suffix does not stop them. The flag fires on **85% of club-seasons** against a
three-Designated-Player limit, so it is a compensation tier; the name now says
so. Binding on brief §35, which must not treat it as designation.

---

## 0. Headline conclusions

Five findings drive every design decision below.

1. **There is an excellent, complete, ID-joined spine for performance and
   salary.** American Soccer Analysis covers MLS 2013–2026 and serves
   performance *and* MLSPA salary under one stable `player_id`. Observed join
   rate: **~100% every season.** Entity resolution inside the spine is a
   non-problem.

2. **Market value is the weak link, not performance.** Transfermarkt coverage of
   the actual MLS population runs 28% (2015) → 60% (2019) → 74% (2022) → 88%
   (2025) *(figures corrected in Phase 2 — see §0.1)*. The project's historical
   depth is capped by *market value*, not by performance data.

3. **Joining the market-value layer costs ~30% of the population.** A
   transparent name+DOB rule auto-resolves **69.8%** of MLS regulars
   (1,292/1,851 as built in Phase 2; 69.2% at discovery). The unmatched are
   concentrated in earlier seasons — a survivorship signature, not random noise.
   Phase 2 confirmed this is **coverage, not matching**: of the largest
   non-match bucket, 86.2% are unrelated people sharing a birth date and 93.7%
   have no record under their name anywhere in Transfermarkt's 50k-player
   universe. Realistic recovery from a better matcher is ≈0.

4. **The "significant transfer" target is probably underpowered.** Across
   2015–2026 there are **47** outbound MLS moves with a reported fee ≥ €5m and
   **18** ≥ €10m. That is roughly four events per season at the €5m threshold.
   *Confirmed in Phase 4 and acted on: at €5m, zero of five rolling-origin folds
   support an AUC claim and the smallest training fold supports zero predictors.
   The target is dropped rather than modelled with a caveat. See §0.3.*

5. **Transfermarkt's terms forbid both scraping and AI/ML training on its
   content.** The CC0 redistribution is a partial but not complete answer.

**Net assessment:** the data foundation is strong enough to build a credible
decision-support system — but *not* the market-value-centric one the brief
implies by default. The recommendation in §9 is a **dual-target design** whose
statistically deep spine is compensation progression, with market value and
transfers as a shallower, coverage-limited, openly-caveated overlay.

---

## 1. Current repository assessment

| Item | State at start of Phase 1 |
| --- | --- |
| Files | `PROJECT_BRIEF.md` only (2,244 lines) |
| `.venv/` | Present, **empty** — `pip 25.2` only |
| Python | 3.13.7 |
| Git | Not initialised |
| Data | None |
| Code | None |

Actions taken this phase (no modelling, no pipeline code):

- `.gitignore` covering venv, all data layers, model artifacts (`.pkl`,
  `.joblib`, and friends), caches, secrets, OS/editor junk.
- `data/{raw,interim,processed,external}/` created with `.gitkeep` placeholders.
  `external/` is included per brief §8 alongside the three layers requested.
- Git initialised; initial commit `8226479`.
- `scripts/discovery/probe_sources.py` — reproducible evidence for this document.

**Phase 2 verification item:** Python 3.13.7 is recent. LightGBM / XGBoost /
CatBoost / SHAP wheel availability on 3.13 must be confirmed before committing
to the environment; falling back to 3.12 is acceptable and cheap to do now,
expensive to do later.

---

## 2. Answers to the required discovery questions

**What data already exists?**
Nothing but the brief. The project starts from zero.

**What data can realistically be acquired?**
MLS player performance (xG, Goals Added, xPass), goalkeeper-specific
performance, team performance, and MLSPA compensation — all 2013–2026, all
free, all under one stable ID, all via a documented public API. Separately,
Transfermarkt market valuations and transfer records via a CC0 redistribution,
with the caveats in §5 and §6.

**What historical period is actually feasible?**
Performance + salary: **2013–2026**, no meaningful qualification.
Market value: usable from ~2020, good from ~2022. See §5 for the arithmetic.

**Which variables are reliable?**
Minutes, appearances, goals, shots, xG, xA, key passes, Goals Added by action
type, pass volume/completion/expected-completion, share of team touches, DOB,
nationality, height, position, base salary, guaranteed compensation, MLSPA
release date. Team-level context metrics.

**Which variables are incomplete?**
Market value (coverage curve in §5). Transfer fees (369 positive fees across
1,595 outbound moves since 2015). Preferred foot (80% in TM). International caps
(74% in TM, and only as a present-day snapshot). Contract expiry (92% in TM,
snapshot only). Roster designation — effectively unavailable historically.

**Which sources can be redistributed?**
The Transfermarkt redistribution is CC0. ASA has no stated licence — treat as
attribution-required and do not redistribute bulk raw responses. MLSPA guides
are public union publications. StatsBomb open data has its own attribution and
non-commercial terms. **`data/raw/` is gitignored across the board**, so the
repository redistributes nothing.

**Which data requires manual acquisition?**
MLSPA raw guides (irregular filenames, mostly PDF pre-2024) — verification
sample only. MLS Club Roster Profiles, if roster designation is pursued.

**What cannot be obtained?**
Historical DP / U22 / Homegrown designation as structured data. Transfer *type*
(sale vs loan vs free vs undisclosed). Non-penalty xG as a separate field.
Raw defensive counting stats (tackles/interceptions/blocks/aerials) — FBref is
inaccessible. Acquisition cost paid *by* MLS clubs is only partially observable.
Injury history. Contract length across the historical panel.

---

## 3. Proposed architecture

### 3.1 Two-tier data design — the central structural decision

```
TIER A · SPINE                            TIER B · OVERLAY
(complete, ID-joined, no ER)              (partial, ER-dependent, ToS-encumbered)

American Soccer Analysis                  transfermarkt-datasets (CC0)
  players        2013-2026                  player_valuations   ~2020-2026 usable
  xgoals         2013-2026                  transfers           thin fees
  goals-added    2013-2026                  players (bio)       snapshot fields
  xpass          2013-2026
  goalkeepers    2013-2026                          |
  teams/*        2013-2026                          |  joined via
  salaries       2013-2026                          |  player_identity_map
        |                                           |  (69% auto, rest queued)
        +-------------------> ANALYTICAL PANEL <----+
                              (player-season)
```

**Tier B is optional by construction.** The pipeline must build, validate and
produce output with the Transfermarkt layer disabled. This is a licensing hedge
(§6), a robustness property, and it forces the undervaluation work to stand on
observable performance and compensation rather than leaning on market value.

### 3.2 Repository layout

```
data/
  raw/         source-fidelity downloads, never edited, gitignored
    asa/       one JSON per endpoint per season
    transfermarkt/
    mlspa/     manually acquired guides
  interim/     parsed, typed, deduplicated; not yet joined
  processed/   analytical panel + feature matrices
  external/    reference tables (position maps, club crosswalk)

src/
  data/        acquisition, parsing, validation
  features/    feature construction, point-in-time assembly
  models/      baselines, main models, calibration, uncertainty
  evaluation/  temporal CV, backtest, ablation, stability
  visualization/
  utils/       config, logging, ID handling, name normalisation

scripts/discovery/   Phase 1 evidence (this phase)
notebooks/           exploration and presentation only
tests/
```

**Divergence recorded at the Phase 7 cleanup.** `src/visualization/` was never
populated. Every chart and the dashboard itself were built in `src/product/`
instead, alongside the scouting layer and the comparables that feed them, because
the visual layer turned out to be inseparable from the reporting layer it
presents. The empty package was removed rather than left as a stub. `notebooks/`
was likewise never created; exploration happened in
`scripts/discovery/probe_sources.py`, which is committed and reproduces every
figure in this document.

### 3.3 Data model

| Table | Grain | Key source |
| --- | --- | --- |
| `players` | player | ASA `/mls/players` |
| `player_identity_map` | player × source | derived (§7) |
| `player_seasons` | player × season | ASA xgoals/xpass (+ team) |
| `player_season_performance` | player × season | ASA xgoals, goals-added, xpass |
| `goalkeeper_season_performance` | player × season | ASA GK endpoints |
| `player_salaries` | player × season × **mlspa_release** | ASA salaries |
| `club_seasons` | club × season | ASA teams/* |
| `market_values` | player × **valuation_date** | TM `player_valuations` |
| `transfers` | transfer event | TM `transfers` |
| `prediction_points` | player × **prediction_date** | derived — the modelling unit |

`player_salaries` and `market_values` are deliberately **event-grained, not
season-grained**: each row carries the date the figure was published. Collapsing
them to a season attribute would destroy the information that makes
point-in-time joins possible. This is the single most important schema decision
for leakage control.

> **Amended in Phase 2.** `player_seasons` and `player_season_performance` are
> grained `player × season` — *not* × club. ASA pools a multi-club season into
> one row (253 such rows, 2013–2026), so those performance totals cannot be
> attributed to a single team environment. The tables carry `team_ids`,
> `n_teams` and `multi_club_season`, and `team_id` is NULL where attribution is
> ambiguous. See §0.1 Correction 1.

### 3.4 Prediction-date convention (proposed)

Prediction date = **1 February of year T+1** — after season T concludes, after
the MLS offseason transfer window has largely resolved, before season T+1
begins. At that date a club knows: season T performance (complete), the final
season-T MLSPA release, and the most recent Transfermarkt valuation batch
(typically the previous December).

Every feature must be justifiable as knowable on that date. Alternatives
(mid-season prediction) are deferred; the offseason convention matches how MLS
recruitment actually operates.

---

## 4. Source matrix

Full detail in [DATA_SOURCES.md](DATA_SOURCES.md). Summary:

| Source | Status | Role |
| --- | --- | --- |
| ASA API — performance | ✅ PRIMARY | Spine |
| ASA API — salaries | ✅ PRIMARY | Spine |
| MLSPA guides | 🟡 SECONDARY | Independent verification sample |
| transfermarkt-datasets (CC0) | 🟡 SECONDARY | Optional overlay |
| Transfermarkt.com direct | ❌ REJECTED | ToS §11.1 |
| FBref | ❌ REJECTED | HTTP 403, Cloudflare challenge |
| StatsBomb Open Data | 🔵 REFERENCE | MLS 2023 only — validation |
| Understat | ❌ REJECTED | No MLS coverage |
| MLS unofficial APIs | ❌ REJECTED | All probed endpoints 404 |
| MLS Roster Profiles | 🟡 PARTIAL | Recent seasons only |

---

## 5. Feasible historical scope — the arithmetic

The brief targets 2015–2026 but instructs: *"do not force this range if data
quality is insufficient."* It is insufficient for market value.

**Complete seasons:** 2013–2025. 2026 is in progress (503 players ≥500 min as of
2026-08-26 vs 622 for full-season 2025), so 2026 is usable as a *target* year —
Transfermarkt has already valued 806 MLS players in 2026 — but **not** as a
feature year.

### Market-value target availability

Requiring ≥70% coverage of the ASA ≥500-minute population, feature year T must
be ≥ 2020.

| Horizon | Feature years T | Target years | Cohorts |
| --- | --- | --- | --- |
| T+3 | 2020, 2021, 2022, 2023 | 2023–2026 | **4** |
| T+2 | 2020 … 2024 | 2022–2026 | **5** |

Four to five cohorts is **thin**. Rolling-origin validation over 4 cohorts
yields perhaps 2–3 honest test folds. Relaxing to ≥40% coverage adds 2018–2019,
but those are exactly the years where valuation is restricted to already-prominent
players — the missingness is strongly non-random and would bias the
undervaluation question in the worst possible direction.

### Compensation target availability

Salary coverage is ~100% from 2013.

| Horizon | Feature years T | Target years | Cohorts |
| --- | --- | --- | --- |
| T+3 | 2015 … 2022 | 2018–2025 | **8** |
| T+2 | 2015 … 2023 | 2017–2025 | **9** |

Roughly **double the cohorts, at near-complete coverage, with an explicit
observation date on every value.**

### Recommendation

Adopt **2015–2026 for the panel** (performance + salary), and set the
*modelling* window per target:

- Compensation-progression targets: **T ∈ 2015–2023**
- Market-value / transfer targets: **T ∈ 2020–2023**, with 2018–2019 run only
  as a documented sensitivity analysis

2013–2014 are retained in the panel for lagged-feature construction (prior-season
trajectory) but not used as feature years.

---

## 5.1 What Correction 2 costs Track 2

Superseding the table above. With coverage measured correctly (§0.1), the ≥70%
bar is first met in **2021**, not 2020:

| Horizon | Phase 1 feature years | Cohorts | Phase 2 feature years | Cohorts | Change |
| --- | --- | ---: | --- | ---: | ---: |
| T+3 | 2020–2023 | 4 | **2021–2023** | **3** | **−1 (−25%)** |
| T+2 | 2020–2024 | 5 | **2021–2024** | **4** | **−1 (−20%)** |

**Three cohorts at a three-year horizon is very thin.** Rolling-origin
validation over three cohorts yields one or two honest test folds — enough to
report an out-of-sample number, not enough to claim a stable one. Practical
consequences for the modelling phases:

- **Prefer the T+2 horizon as Track 2's primary**, with T+3 reported as a
  secondary. Four folds is not comfortable, but three is worse.
- **Report fold-level results individually**, never only a mean across folds. A
  mean over two test folds conceals more than it conveys.
- **Hyperparameter search must stay minimal.** With this few folds, any
  meaningful search overfits the validation scheme itself.
- **2020 is available at 64.4% coverage** if the bar is relaxed, restoring the
  fourth T+3 cohort. That is a defensible trade — but 2020 is the
  COVID-shortened season with a single December MLSPA release and 466 qualifying
  players, so it is atypical on several axes at once. Recommend running it as a
  documented sensitivity arm rather than folding it into the primary window.

**This strengthens the dual-target rationale rather than weakening it.** Track 1
(compensation progression) is unaffected by this correction — it keeps 8–9
cohorts at ~100% coverage, and it is now carrying proportionally more of the
project's statistical weight than Phase 1 anticipated. Track 2 remains the
headline framing a sporting director recognises, but it is closer to a
well-instrumented case study than to a robustly validated model, and the
write-up must say so plainly.

---

## 6. Data gaps and what is lost

| Gap | Consequence | Mitigation |
| --- | --- | --- |
| Market value pre-2020 | Halves usable cohorts for the headline target | Compensation target carries the statistical weight (§9) |
| Roster designation (DP/U22/HG) history | Cannot model MLS roster mechanics directly — brief §16 and §35 partially unmet | **Derived, clearly-labelled proxies**: `is_high_earner` from the salary distribution, `u22_eligible` from age + contract timing. Labelled *estimated*, never presented as true designation. Brief §16 warns against reconstructing budget mechanics on unreliable data — heeded. |
| No `transfer_type` | Fee=0 conflates free / loan / out-of-contract / undisclosed | Model the hurdle as **P(fee-bearing sale)** rather than P(transfer); treat fee=0 as censored-or-zero and run sensitivity on both readings |
| Raw defensive counting stats | No tackles/interceptions/blocks/aerials | ASA Goals Added `Interrupting` + `Fouling` cover defensive value on a value-added scale — arguably better for valuation, worse for scout-familiar description |
| Non-penalty xG not separable | Penalty takers' xG/90 inflated | Flag high-penalty players; use Goals Added `Shooting` as a penalty-diluted alternative |
| Contract length / expiry history | Cannot model contract-year effects or leverage | TM `contract_expiration_date` is a present-day snapshot only — **banned as a feature** (§7). Gap accepted and documented. |
| Injury / availability history | Availability risk unobserved | Minutes-based availability proxies only; state the limitation in the scouting layer |
| Acquisition cost to MLS clubs | Opportunity Score's cost side is partly unobservable | Use guaranteed compensation as the observable cost anchor; label any acquisition-cost figure *estimated* per brief §30 |

---

## 7. Leakage risks identified

These are concrete, observed hazards — not a generic checklist. Full audit lands
in `LEAKAGE_AUDIT.md` in Phase 3.

### 7.1 Snapshot fields masquerading as historical (HIGH)

`transfermarkt-datasets/players.csv` carries present-day values with no date:

- `market_value_in_eur`, `highest_market_value_in_eur` — **directly encodes the
  target's future.** `highest_market_value_in_eur` is close to a labelled answer.
- `international_caps`, `international_goals` — career-to-date *as of today*.
- `contract_expiration_date`, `current_club_id`, `current_club_name`,
  `last_season` — future club and future status.

**Rule: no field from `players.csv` enters the model except `date_of_birth`,
`country_of_citizenship`, `height_in_cm`, `foot`, and `position`/`sub_position`
— and even position must be checked against ASA's contemporaneous position.**
Market-value features must come exclusively from `player_valuations` filtered to
`date <= prediction_date`.

### 7.2 ASA career-season list (HIGH)

`/mls/players.season_name[]` enumerates a player's full MLS career, including
seasons after the prediction date. Presence of a future season leaks both
survival and continued MLS employment. **Banned as a feature; usable only for
building the population frame with an explicit date filter.**

### 7.3 Future-dated transfer rows (HIGH)

**492 transfer rows carry dates after 2026-08-26**, 385 of them exactly
`2026-12-31`. These are contract-end placeholders, not events. Ingesting them
naively creates phantom transfers dated in the future. **Filter
`transfer_date <= as_of_date` and quarantine placeholder dates
(`12-31`, `06-30`, `01-01` with zero fee) for review.**

### 7.4 Salary release timing (MEDIUM — controllable)

`mlspa_release` makes this tractable, and it must actually be used. A 2023
season salary published `2023-09-15` is knowable at a 2024-02-01 prediction
date; the `2024-04-30` release is not. **Join salary as-of, never by season key.**
The 2020 season has only a `2020-12-01` release — handle explicitly.

### 7.5 Valuation batch timing (MEDIUM — controllable)

Transfermarkt revalues in ~2 large batches/year (2023-08-22: 536 players,
2023-12-18: 517). Market-value features must be the **last batch at or before
the prediction date**, and the target the **first batch at or after T+k**. Using
"the 2023 value" without a date silently mixes both.

### 7.6 Season-complete statistics (MEDIUM — accepted)

ASA season aggregates and `goals_added_above_avg` (centred on the season's
league mean) are only knowable once season T ends. The 1-Feb-of-T+1 prediction
date accommodates this. Any future move to mid-season prediction invalidates it.

### 7.7 Imputation and preprocessing leakage (MEDIUM)

Per brief §12 and §24: every learned parameter — imputation values, scalers,
target encodings, league-strength coefficients, calibration, thresholds,
comparable-player neighbourhoods — must be fit **within the training window
only**. The comparable-player system (§36) is the easiest place to get this
wrong: a "similar historical player" must be similar on information available at
T, and their *subsequent* trajectory may be shown but never used as a feature.

### 7.8 Population-frame leakage (SUBTLE, HIGH)

Defining the modelling population as "players we could match to Transfermarkt"
conditions on a *future* property — being retained in a 2026 snapshot. The
population frame must be fixed from **ASA at time T** (played ≥N minutes in
season T), with match status carried as an observed indicator, never as a
filter.

---

## 8. Financial multicollinearity and circularity risks

### 8.1 Base salary vs guaranteed compensation — measured, not assumed

| Season | n | Pearson | Pearson (log) | Spearman | % with GC > base |
| --- | --- | --- | --- | --- | --- |
| 2015 | 585 | 0.9933 | 0.9932 | 0.9799 | 60% |
| 2018 | 719 | 0.9661 | 0.9909 | 0.9876 | 61% |
| 2021 | 890 | 0.9903 | 0.9961 | 0.9906 | 67% |
| 2023 | 962 | 0.9675 | 0.9956 | 0.9902 | 73% |
| 2025 | 997 | 0.9678 | 0.9953 | 0.9896 | 76% |

These two are **near-redundant as levels** (ρ ≈ 0.98–0.99 every season). But the
*gap* is economically distinct: guaranteed compensation includes amortised
signing bonuses and acquisition costs, which is the closest observable proxy for
what a club actually invested to sign the player. The share of players with a
premium rises steadily, 60% → 76%.

**Proposed treatment:** carry `log1p(guaranteed_compensation)` as the level, and
`guaranteed_compensation / base_salary - 1` as a separate low-collinearity
"acquisition premium" feature. Do **not** include both levels. To be confirmed
with VIF and grouped permutation importance in the modelling phase.

### 8.2 Circularity hazards

| Hazard | Why it matters |
| --- | --- |
| Market value → future market value | Transfermarkt values are anchored on prior values. A "market-informed" model predicting future value from current value is largely modelling TM's own updating rule, not player development. Brief §21's Model A/B split exists precisely for this; the comparison must be reported honestly. |
| `transfers.market_value_in_eur` → fee | This is the TM valuation *at transfer date*. Predicting fee from it is near-circular; TM also revalues *in response to* transfers. Ban as a fee-model feature. |
| Transfer event → subsequent valuation | A transfer causes a revaluation. "Future market value" and "transfer occurred" are **not independent targets** — a player who moves for a large fee is revalued upward. Treat as one economic event viewed two ways. |
| Salary → market value | MLS salaries are public and Transfermarkt valuers read them. This contaminates the brief §32 question ("does salary add information beyond performance?"): a positive result may reflect valuers reading the salary guide, not salary containing private information. **Must be stated explicitly whenever that result is reported.** |
| Salary → salary target | If the compensation-progression target is used, current salary is mechanically related to future salary (contracts, raises, options). The naive "previous salary" baseline is therefore strong and must be beaten, not merely reported alongside. |

### 8.3 Monetary feature audit

Per brief §20, every monetary variable gets a registry row: `feature_name`,
`economic_meaning`, `observation_date`, `available_at_prediction_time`,
`future_information_possible`, `derived_from_target`,
`mathematically_dependent_on_other_features`, `safe_for_model`, `reason`.
Delivered in Phase 3 alongside `LEAKAGE_AUDIT.md`.

---

## 9. Modelling risks and the target-design recommendation

### 9.1 Sample-size reality

| Quantity | Observed |
| --- | --- |
| Player-seasons ≥500 min, 2015–2025 | ~5,500 (≈500/season) |
| Distinct players ≥500 min, 2015–2025 | 1,851 |
| Resolvable to Transfermarkt | 1,281 (69.2%) |
| Market-value cohorts (T+3, ≥70% coverage) | 4 |
| Compensation cohorts (T+3) | 8 |
| MLS outbound moves with fee > 0, 2015–2026 | 369 |
| … with fee ≥ €5m | **47** |
| … with fee ≥ €10m | **18** |

### 9.2 The transfer-classification power problem

47 events at €5m across 11 seasons ≈ 4/season. Splitting temporally leaves a
handful of positives per test fold. **A calibrated, stable classifier is not
credible at that threshold.**

Options, in order of preference:

1. Set the threshold from the observed distribution (median €675k, p90 €6.0m) —
   **€1m gives n=156**, workable if still modest.
2. Predict *any* fee-bearing outbound sale (n=369) and model fee magnitude
   separately, conditional on sale — the brief §18 hurdle structure, with the
   honest caveat that "fee=0" is censored rather than truly free.
3. If a power check fails, **report that it fails.** The brief is explicit:
   *"Do not force conclusions when sample sizes are inadequate."*

### 9.3 Recommended dual-target design

This is the main recommendation of Phase 1 and the main thing to accept or
reject at the gate.

**Track 1 — Compensation progression (statistical backbone).**
Target: `log1p(guaranteed_compensation)` at T+2 and T+3, and a transparent
breakout flag (compensation at least doubles). Near-complete coverage,
8–9 cohorts, explicit observation dates, and it is denominated in the currency
an MLS club actually spends. Weaknesses: MLS roster mechanics distort
compensation; salary is sticky within contracts; it measures *cost*, not
*resale value*.

**Track 2 — Market value & transfer outcome (headline, coverage-limited).**
Targets: `log1p(market_value)` at T+2/T+3, market value doubling, and
P(fee-bearing sale). 4–5 cohorts, ~69% ER coverage, non-random missingness.
Weaknesses: everything in §7 and §8; strengths: it is what the brief asks for
and what a sporting director recognises.

**Track 3 — Agreement analysis.** Do the two tracks rank the same players? Where
they diverge, why? This is a genuine analytical contribution rather than a
workaround, and it directly serves brief §32 and §49.

**Trade-off stated plainly:** this makes the project less purely
"market-value forecasting" than the brief's default reading. It is proposed
because the data supports it and does not adequately support the alternative.
**This is a decision for the gate, not one to be taken silently.**

### 9.4 Other modelling risks

- **Thin folds.** With 4–8 cohorts, hyperparameter search will overfit the
  validation scheme. Recommend a fixed, small search space, strong priors toward
  regularisation, and reporting fold-level variance rather than only means.
- **Position imbalance.** Brief §23 wants 8 position-specific models. At
  ~500 player-seasons/season, per-position models will be underpowered for
  several groups. Plan: pooled model with position interactions as the default,
  and test separate models empirically only where n supports it.
- **Goalkeepers.** Must be modelled separately (ASA provides distinct GK
  endpoints) and never ranked against outfielders on the same scale.
- **Survivorship in the target.** Players who leave MLS may lose valuation
  coverage — a target that is missing precisely because a player succeeded
  abroad, or failed out of the league. Missingness of the *target* must be
  analysed as an outcome in its own right, not dropped.
- **Messi/Miami regime shift.** 2023 onward includes an unprecedented MLS
  spending and attention shift. Model stability across 2022→2024 needs explicit
  checking (brief §48).

---

## 10. Entity-resolution risks

### 10.1 Inside the spine: solved

ASA performance ↔ ASA salary share `player_id`. Observed join ~100% each season.
No matching required.

### 10.2 ASA → Transfermarkt: measured

Population = 1,851 players with ≥500 minutes in ≥1 season, 2015–2025. ASA
`birth_date` present for **100%** of them; Transfermarkt `date_of_birth` present
for 100% of its MLS universe. DOB is therefore a genuine blocking key.

| Tier | Rule | n | Share |
| --- | --- | --- | --- |
| T1 | Exact normalised name + exact DOB | 1,215 | 65.6% |
| T2 | Exact DOB + shared name token (≥4 chars) | 66 | 3.6% |
| T3 | Exact DOB + ambiguous token — **manual review** | 1 | 0.1% |
| T4 | DOB present in TM but no name overlap — treat as no match | 528 | 28.5% |
| — | DOB absent from TM entirely | 41 | 2.2% |
| | **auto-resolvable (T1+T2)** | **1,281** | **69.2%** |

**Zero ambiguous matches on exact name+DOB across the whole population.** Name +
DOB is effectively a unique key when both sides have the player — the residual
is a *coverage* problem, not a *matching* problem.

Nickname handling is the recoverable part: ASA "Maxi Urruti" vs TM "Maximiliano
Urruti" (DOB 1991-02-22) is a real player present on both sides that a strict
rule misses. Other observed variants: "Nélson Haedo Valdez"/"Nelson Valdez",
"Josh Yaro"/"Joshua Yaro", "Ezequiel Barco"/"Esequiel Barco". A DOB-blocked
fuzzy tier with a **manual review queue** should recover a meaningful slice.

### 10.3 The unmatched are not random — survivorship

Unmatched players by their **last** ≥500-minute season:

| 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 65 | 66 | 81 | 67 | 62 | 36 | 52 | 49 | 48 | 30 | 13 |

Corroborated by the shape of `players.csv`: 22,292 rows have `last_season` =
2025 versus ~1,600–2,000 per year for 2012–2023. Matt Besler, Jeff Larentowicz,
Darlington Nagbe and Axel Sjöberg return **zero** rows despite substantial MLS
careers and live transfermarkt.com pages.

**Conclusion: the CC0 redistribution prunes players who exit the covered
competitions.** Any market-value panel built from it is conditioned on
"still present in a 2026 snapshot" — a textbook survivorship filter, and exactly
the bias brief §46 demands be investigated.

**Mitigations:** (a) fix the population frame from ASA, never from match
success; (b) carry `tm_matched` as an observed covariate and test whether it
predicts outcomes; (c) report every result on both the full ASA frame and the
matched subset; (d) run the compensation track — unaffected by this bias — as
the control.

### 10.4 `player_identity_map` design

Per brief §10:

| Column | Purpose |
| --- | --- |
| `canonical_player_id` | ASA `player_id` — ASA is the spine, so it owns identity |
| `source` | `asa` / `transfermarkt` / `mlspa` |
| `source_player_id` | native ID, or a synthetic key for MLSPA (no IDs) |
| `source_name` | name as it appears at source |
| `matching_method` | the tier that produced the match, or `no_match` |
| `confidence` | tier-derived score, or 1.00 once a reviewer has confirmed the row |
| `manual_review_flag` | everything but an exact name+DOB agreement, until a human rules on it |

**Uncertain matches are never silently merged.** As built in Phase 2 the weak
tiers merged with the flag set; §0.2 Resolution 3 measured what that cost, and
Phase 4 stopped it. A tier outside `entity_resolution.auto_accept_methods` now
records its candidate in `proposed_source_player_id` and leaves
`source_player_id` null, so the pair stays reviewable and no downstream join can
reach it. The map gained `accepted_via`, `proposed_*` and the reason code
`tier_not_auto_accepted`; the current schema is tabulated in DATA_DICTIONARY.md,
with the per-tier error rates beside it.

---

## 11. Licensing and access risks

| Risk | Severity | Position |
| --- | --- | --- |
| Transfermarkt ToS §11.1 forbids scraping **and AI/ML training on its content** | **HIGH** | Never scrape directly. Use only the CC0 redistribution. State the upstream conflict openly in README / METHODOLOGY / MODEL_CARD. Keep Tier B optional so the project degrades gracefully if the layer must be dropped. |
| ASA has no published licence | MEDIUM | Official client libraries signal sanctioned use. Attribute prominently, rate-limit, cache, do not redistribute bulk raw responses. |
| CC0 claim on derived Transfermarkt data | MEDIUM | A third party's CC0 declaration does not extinguish upstream rights. Documented rather than glossed. |
| FBref inaccessible | LOW (resolved) | Rejected. Capability loss documented in §6. |
| StatsBomb non-commercial terms | LOW | Reference/validation only. |
| Bulk data in git history | LOW (mitigated) | All data layers gitignored from commit 1. |

The gate should treat this as a genuine decision point. The honest framing: this
is a portfolio project, the redistribution is CC0 and widely used in public
soccer analytics, and the alternative is dropping market value entirely. The
recommendation is to proceed with the CC0 layer, disclose the conflict
prominently, and keep the pipeline functional without it — but a reviewer could
reasonably prefer Tier A only, and the architecture supports that choice at
essentially zero cost.

---

## 12. Implementation plan

**Phase 2 — Ingestion & entity resolution**
Config-driven ASA acquisition, **paginated by season** (the 10,000-row cap is a
silent-truncation trap). Transfermarkt CC0 download with a pinned snapshot date.
Typed `interim` tables. `player_identity_map` with tiered matching and a manual
review queue. Automated data-quality report (brief §11) computed from real data.
Tests: name normalisation, DOB blocking, tier assignment, pagination
completeness.
*Gate: is the identity map trustworthy, and is the quality report honest?*

**Phase 3 — Panel construction, leakage audit & feature registry**
`prediction_points` at 1 Feb of T+1. As-of joins for salary
(`mlspa_release <= prediction_date`) and market value (last batch ≤ prediction
date). Missingness analysis (brief §12). `LEAKAGE_AUDIT.md`, monetary-feature
audit (§20), feature registry (§43). Critical test: a season-T+1 value cannot
enter features at T.
*Gate: can we state exactly what the model knew at each historical date?*

**Phase 4 — Features & targets**
Per-90s, age curves, trajectory deltas, availability, team-relative and
possession-adjusted metrics, separate GK feature set, league-strength
groundwork. Both target tracks (§9.3), plus the transfer-threshold power check.
*Gate: are the targets defensible and adequately powered?*

**Phase 5 — Modelling & temporal validation**
Baselines (previous value / previous salary / age + performance), Ridge/Elastic
Net, then GBDTs. Rolling-origin validation. Multicollinearity diagnostics.
Ablation (§33). Position-model comparison. Uncertainty via conformal/quantile
methods with interval-calibration checks.
*Gate: does it beat the naive baseline out-of-sample, and are the intervals calibrated?*

**Phase 6 — Business evaluation, undervaluation signal, Opportunity Score**
Historical backtest against the baselines in §29. Residual-based undervaluation
signal, tested for genuine out-of-sample value (§31). Opportunity Score with
every component labelled observed / estimated / predicted / simulated / assumed.
Stability and robustness (§34, §48).
*Gate: does the signal add information beyond "pick cheap players"?*

**Phase 7 — Product & documentation**
Dashboard, scouting layer, comparable players, explainability. README,
METHODOLOGY, MODEL_CARD, SCOUTING_FRAMEWORK, DECISION_FRAMEWORK,
DATA_DICTIONARY, EXECUTIVE_SUMMARY.
*Gate: the mock professional review (§51) → FINAL_REVIEW.md.*

---

## 13. Phase 1 gate review

### What was completed

Repository scaffolding (`.gitignore`, layered `data/` tree, git initialised,
initial commit). Full read of `PROJECT_BRIEF.md` (2,244 lines). Empirical
investigation of ten candidate data sources, five verified working and four
rejected with reasons. Coverage, licensing, entity-resolution, leakage,
circularity and modelling risk assessment. Two required documents produced, plus
a reproducible probe script.

### Files created

| File | Purpose |
| --- | --- |
| `.gitignore` | venv, data layers, model artifacts, secrets, OS/editor junk |
| `data/{raw,interim,processed,external}/.gitkeep` | Layered structure, no data committed |
| `scripts/discovery/probe_sources.py` | Reproduces every number in these documents |
| `DISCOVERY.md` | This document |
| `DATA_SOURCES.md` | Source register |

### Tests run

No unit tests — no production code exists yet. The probe script runs end-to-end
against live sources and reproduces every figure quoted here.

### Results observed

See §0 and §5, §9, §10. Principal quantitative findings: ASA covers 2013–2026
with ~100% internal salary↔performance join; Transfermarkt MLS coverage rises
14%→>100% across 2015–2026; ASA→TM auto-resolution 69.2% with zero name+DOB
ambiguity; 47 outbound transfers ≥ €5m in 11 seasons; base vs guaranteed
compensation correlate at ρ ≈ 0.98–0.99.

### Assumptions made

- A 1-Feb-of-T+1 prediction date is the right convention for an offseason
  recruitment decision. **Proposed, not yet validated.**
- ≥500 minutes is a reasonable inclusion threshold. Chosen for discovery
  measurement; the real threshold should be set empirically in Phase 3.
- ASA's rate limiting tolerates season-by-season querying with backoff.
  Consistent with observed behaviour; not stress-tested.
- ASA salary figures faithfully reproduce MLSPA. **To be verified** against raw
  MLSPA guides in Phase 2.

### Unresolved issues — for the gate

1. **Dual-target design (§9.3)?** Accept compensation progression as the
   statistical backbone, or insist on market value as the sole headline target
   and accept 4 cohorts?
2. **Transfermarkt licensing (§11)?** Proceed with the CC0 layer and disclose,
   or build Tier A only?
3. **Transfer threshold (§9.2)?** €1m (n=156), or a stricter threshold with a
   documented power failure?
4. **Roster designation (§6)?** Accept labelled proxies, or omit the MLS roster
   dimension entirely?
5. **Python 3.13 vs 3.12?** Cheap to settle now, expensive later.

### Data limitations (summary)

Market value thin before 2020; ~31% of MLS regulars unmatchable to Transfermarkt
with survivorship concentration in early seasons; no transfer type; no
historical roster designation; no raw defensive counting stats; no injury or
contract history; penalties not separable from xG.

### Risks

Highest: (a) snapshot fields from `players.csv` leaking the target — mitigated
by an explicit field whitelist; (b) survivorship bias from Transfermarkt
pruning — mitigated by fixing the population frame in ASA and running the
compensation track as a control; (c) thin temporal folds — mitigated by
constrained search and fold-level variance reporting; (d) transfer
classification being underpowered — mitigated by a pre-registered power check
with a stated willingness to report failure.

### Acceptance criteria

| Brief §5 requirement | Status |
| --- | --- |
| Proposed architecture | ✅ §3 |
| Current repository assessment | ✅ §1 |
| Source matrix | ✅ §4 + DATA_SOURCES.md |
| Data gaps | ✅ §6 |
| Licensing / access risks | ✅ §11 |
| Entity-resolution risks | ✅ §10 |
| Leakage risks | ✅ §7 |
| Financial-feature / circularity risks | ✅ §8 |
| Modelling risks | ✅ §9 |
| Implementation plan | ✅ §12 |
| `DISCOVERY.md` created | ✅ |
| `DATA_SOURCES.md` created | ✅ |
| No fabricated data / URLs / statistics | ✅ all figures reproducible via the probe script |

**Phase 1 meets its acceptance criteria.**

### What should change before proceeding

Nothing in the discovery work itself. Phase 2 should not begin until the five
questions above are answered, because items 1 and 2 change what gets built.

### Gate question: *"Would I trust the proposed data foundation enough to build the project?"*

**Senior data engineer:** Yes. A stable-ID, single-source spine covering
2013–2026 with a ~100% internal join is a better foundation than most public
soccer projects get. The 10,000-row cap and the future-dated transfer rows are
exactly the traps that silently corrupt pipelines, and both are now known before
any code is written.

**Soccer data analyst:** Mostly. Goals Added is a genuinely good position-neutral
value framework and the GK model is separate, as it must be. Losing FBref costs
scout-legible defensive and progressive-action counts — a real loss for the
scouting narrative, not for the modelling.

**MLS sporting director:** Conditionally. Compensation is the number I actually
control, so a model denominated in it is *more* useful to me, not less. But I
would want the market-value view too, and I need to be told plainly that
pre-2020 valuations are sparse — otherwise I will over-read the history.

**Hiring manager:** Yes, and the failures are the interesting part. Quantifying a
69.2% match rate, diagnosing survivorship from `last_season` distribution shape,
and counting 47 transfers above €5m before promising a breakout classifier is
the work that distinguishes this from "downloaded a dataset, trained XGBoost."
The dual-target proposal shows the candidate reshaped the question to fit the
evidence instead of forcing the evidence to fit the question.

---

**STOP — Phase 1 complete. Awaiting review and decisions on the five open
questions in §13 before beginning Phase 2.**
