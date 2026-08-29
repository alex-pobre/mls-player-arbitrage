# PHASE 7 REVIEW — Product and documentation

**Gate:** the mock professional review of brief §51 → `FINAL_REVIEW.md`.

**Verdict: the project is complete, with two objections standing.** Both need
data the project does not have. METHODOLOGY §23.6 made that outcome available
before the review was written, so it is a result rather than a hedge.

---

## 1. The pre-registered gate conditions

Written into METHODOLOGY §23 before any product code existed.

| Condition | Verdict |
| --- | --- |
| §23.1 — three numbers on the Opportunity Board **itself** | **Met.** Detection floor, interval width, weighting sensitivity, above the table, asserted by tests that slice out the board section specifically |
| §23.2 — show *which players* change under alternative weightings | **Met.** A churn table naming who drops and who enters, per weighting |
| §23.3 — no player-level number without its uncertainty | **Met.** Every projection with its interval; sale likelihood as a decile; unscoreable players counted rather than omitted |
| §23.4 — the scouting layer states what the model does not know, per player | **Met.** Limitations generated from each player's own gaps |
| §23.5 — comparables point-in-time or not at all | **Met**, at a stricter standard than first drafted — see §3.1 |
| §23.6 — the mock review may fail | **Met.** It concludes *complete with two objections standing*, and three further objections were fixed while writing it |
| §23.7 — the honest headline, forbidden phrasings | **Met.** README, EXECUTIVE_SUMMARY, the dashboard's overview and FINAL_REVIEW all open at the same precision; a test asserts the forbidden phrasing appears only inside its own negation |

---

## 2. What was built

| File | Purpose |
| --- | --- |
| `src/product/comparables.py` | Brief §36 — point-in-time historical comparables with subsequent trajectories |
| `src/product/explain.py` | Brief §28 — exact TreeSHAP, grouped by feature family, phrased as association |
| `src/product/scouting.py` | Brief §37 — per-player reports, questions and limitations |
| `src/product/dashboard.py` | Brief §39 — nine pages, one self-contained HTML file |
| `DECISION_FRAMEWORK.md` | Brief §38's seven questions |
| `SCOUTING_FRAMEWORK.md` | How to read a report, and what the model cannot see |
| `FINAL_REVIEW.md` | Brief §51 |
| `tests/test_product.py` | 36 tests |

**429 tests passing**, up from 393 at the Phase 6c gate.

---

## 3. Faults found in this phase's own work

Three, and all three produced output that looked entirely reasonable — which is
the characteristic failure mode of a product layer, as distinct from a modelling
layer where a wrong number is usually visible.

### 3.1 Comparables that were plausible and wrong

The target player was z-scored against a group containing only himself. His
season group had one member, so its mean was him, its standard deviation was
NaN, and **every one of his standardised features came out as 0.0**. The "most
similar" players were therefore not similar to him at all — they were the players
closest to their own season's average.

For a 22-year-old defensive midfielder it returned five plausible names, four of
them aged 26 to 29. Nothing in the output looked wrong; it looked like a
comparables list. Found by reading it and asking why a 22-year-old's peers were
28.

Fixed by standardising his season's whole population. The same query now returns
five young, low-paid, high-minute defensive midfielders — two of the three with
observed outcomes doubled in value.

### 3.2 A completeness check that could never fire

Found by writing the test for §3.1. `_standardise_within_season` ends in
`.fillna(0.0)`, which is correct for a season whose feature is constant and wrong
as a completeness test: a **genuinely missing** value also arrives as 0.0, which
is the season mean in standardised units. The guard that checked `np.isfinite` on
the standardised vector therefore passed every row, and a player with no recorded
output would have been compared as though he were exactly average at it.
Completeness is now checked on the raw features, on both sides of the comparison.

### 3.3 A chart that would have blanked silently

The dashboard serialises Plotly figures into a `<script>` block. Python's default
`json.dumps` writes a non-finite float as the bare token `NaN`, which is a
JavaScript parse error — `Plotly.newPlot` never runs, the chart renders as an
empty div, and nothing appears anywhere a non-developer would look. A silently
blank chart on a recruitment dashboard is worse than a crash, because a reader
assumes there was nothing to plot.

DQ-022 could not have caught this: that JSON never lands on disk as a document
for it to scan. Now `allow_nan=False`, and the one aggregation that could produce
a NaN filters it first. Raised by the Data Engineer reviewer in `FINAL_REVIEW`,
which is what the review being able to fail is for.

### 3.4 One the tests forced, which was a design gap rather than a bug

A test asserted the board's `no valuation` row flag appears. It never can — the
full Opportunity Score requires a valuation, so those players are not at the
bottom of the ranking, they are **not in it**. The flag was the wrong instrument.
The board now states that 110 of 559 players in the season cannot appear on it at
all, that this is data availability rather than assessment, and that the
unscoreable are systematically cheaper — which is the direction that matters for
a search for undervalued players.

---

## 4. Assumptions

- **Comparables use five features and require the same position.** Style is not
  observable in this data; a cross-position similarity would be a number with no
  soccer behind it.
- **A two-season gap for comparables.** With a T+2 horizon this is what makes a
  comparable's own outcome already history at the target's prediction date. It
  costs pool size for early targets, which is stated in the output.
- **Contributions come from a refit LightGBM with the parameters `zoo` chose**,
  because `zoo.fit_tree` returns predictions rather than the estimator and
  widening its return type would change a module every phase depends on.
- **The dashboard loads Plotly from a CDN.** Offline it degrades to tables, which
  carry every disclosure; no chart is load-bearing for a caveat.
- **Reports are generated for the most recent scored season (2023).** Earlier
  seasons are reproducible with `--season`.

---

## 5. Unresolved issues and risks

0. **The product layer does not run under the ASA-only tier, and the
   Opportunity Score degrades silently there.** Found by the Phase 7 cleanup's
   end-to-end run rather than by Phase 7 itself, because the Phase 6c ASA-only
   run predated the product layer. `scouting` raises `KeyError:
   'score_sale_t2'`; underneath that, `opportunity.score()` drops the four
   components the overlay supplies, renormalises onto acquisition cost alone,
   and returns a cheapness ranking under the name Opportunity Score for all
   3,247 rows. **The highest-priority defect in the repository**, described in
   `FINAL_REVIEW` §9.3. Unfixed: whether the right behaviour is to refuse to
   score or to score and label the degradation is a design decision about what
   the fallback tier is for, not a cleanup.

1. **The two objections in `FINAL_REVIEW` §7 stand** — no pre-MLS data, and
   roster mechanics confounding the compensation residual. Both are data limits.
2. **Five `json.dumps` call sites still leave `allow_nan` at its default.**
   Covered by DQ-022, no document carries a bare token, and deliberately not
   changed after the final pipeline run.
3. **The dashboard is a static artefact.** It rebuilds from committed code in
   seconds, but a reader looking at a stale file has no indication beyond the
   generation timestamp in the header.
4. **Explanations are computed for the shortlist only.** Extending to the whole
   population is one fit per season and was not needed for the deliverable.
5. **The comparables pool is thin for early seasons.** A 2019 target draws from
   2017 alone. The output says so rather than padding it.
6. **The scouting reports are not a Phase 7 finding.** They present Phase 5 and 6
   results in a per-player form; nothing in them is new evidence, and the
   detection floor in each one says as much.

---

## 6. Acceptance criteria

| Criterion | Status |
| --- | --- |
| Dashboard, per brief §39's page list | ✅ nine pages, self-contained |
| Scouting layer, per §37's structure | ✅ including per-player questions and limitations |
| Comparable players, leakage-free | ✅ two-season gap, tested |
| Explainability, non-causal, correlation-aware | ✅ exact TreeSHAP, grouped, generated phrasing |
| Every §44 document present | ✅ README, METHODOLOGY, MODEL_CARD, DATA_SOURCES, DATA_DICTIONARY, LEAKAGE_AUDIT, DISCOVERY, SCOUTING_FRAMEWORK, DECISION_FRAMEWORK, EXECUTIVE_SUMMARY |
| The three numbers on the board itself | ✅ asserted against the board section, not the page |
| Disclosures cannot drift from the analysis | ✅ config figures tested against the generated reports |
| Mock professional review, capable of failing | ✅ two objections standing, three fixed during it |
| Tests | ✅ **429 passing** |

---

## 7. What the project ends up claiming

Not that it found undervalued MLS players.

**That it built an apparatus capable of establishing what it could and could not
have detected, and reported that its own evaluation lacks the power to resolve
the effect size that matters** — while having ample power for a large one, and
while establishing several things that sit far above that floor:

- ranking on current performance destroys value, decisively;
- salary carries information a third-party valuation does not;
- the model beats random selection at *p* = 0.001 and has not been shown to beat
  picking cheaply;
- and the population most likely to appreciate is the one every change-based
  signal in the system is blind to.

The product layer's job was to carry that claim without softening it. The board
leads with three caveats before the ranking, the score is an ordering rather than
an expectation, every projection carries an interval spanning a factor of nine,
and each player report ends with what the model does not know about him
specifically.

---

**STOP.** Phase 7 is complete and awaits the gate decision.
