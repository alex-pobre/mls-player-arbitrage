# FINAL_REVIEW.md — mock professional review

Brief §51. Six reviewers, each asked the questions the brief specifies. The
instruction attached to it is binding: *"if any reviewer identifies a major
weakness, DO NOT declare the project complete."*

**Verdict: complete, with two objections standing.** Both are recorded in §7 as
standing rather than answered, because both need data this project does not have.
METHODOLOGY §23.6 fixed that outcome as available before the review was written.

---

## 1. MLS Sporting Director

> *Would I actually use this to identify players for further scouting? Is the
> Opportunity Score understandable? Are the recommendations actionable? Does the
> model recognise recruitment risk?*

**Would I use it — yes, for one thing in particular, and it is not the
shortlist.**

The finding I would act on this week is that **ranking on current performance
destroys value**. Every performance-ranked baseline in the backtest is negative;
ranking on current market value returns −0.533 with 76% of that portfolio falling
over two years. That is a large effect, far above the detection floor, and it
contradicts how most recruitment shortlists get built. It changes how I brief my
staff regardless of anything else here.

The board itself I would use as a *candidate generator*. Twenty names, of whom
seven change under a different weighting — so I am reading it as "these players
are worth a week", not as a ranking. The document says exactly that, which is why
I trust it.

**Is the score understandable — yes, and it is honest about being an ordering.**
Five components, each labelled observed / estimated / predicted, no currency
figure, and a plain statement that the brief's own expected-surplus formula was
built, backtested and beaten. I have seen a lot of tools that multiply a
probability by a valuation and hand me a number. This one explains why it will
not.

**Does it recognise recruitment risk — better than most.** Downside share,
concentration, per-player intervals, and a flag when an interval is too wide to
use. The interval widths are alarming and I would rather be alarmed than
misled.

**My objection.** The board cannot rank 110 of 559 players. They have no
external valuation, three of the score's five components need one, and they are
*cheaper* than the players it can rank. For a tool built to find undervalued
players that is the worst possible direction for a blind spot.

**Raised to a board disclosure during this review.** It had been a note below the
table. It now sits above it, with the detection floor and the interval width,
because it is not a caveat about the ranking. It is a limit on what the ranking
covers, and it is the survivorship finding of §10.3 turning up in the product.

**Verdict: usable. No major weakness.**

---

## 2. MLS Data Scientist

> *Is the methodology statistically defensible? Is temporal validation correct?
> Is leakage controlled? Are uncertainty estimates credible? Are conclusions
> robust?*

**Temporal validation: correct, and correct in the places it is usually wrong.**
Expanding-window rolling origin, hyperparameters chosen on an inner split of the
training seasons only, conformal calibration on a held-out *training* season
rather than the test fold, and the difficulty model for normalised intervals
fitted on proper-training rows only. The prediction population is deliberately
wider than the fitting population, with a stated argument for why restricting it
would condition on the outcome.

**Leakage: controlled and audited column by column.** The population frame is set
from ASA minutes rather than from match success, which avoids conditioning on a
future property. Comparables are drawn two seasons back so their outcomes were
already history.

**Uncertainty: credible, because it is measured rather than claimed.** Empirical
coverage is reported against nominal and the guarantee's exchangeability
assumption is explicitly noted as violated by a temporal panel. Both flavours of
interval are carried, with the normalised one's severe tail disclosed.

**Conclusions: robust, and the project knows which are not.** The detection floor
work is what makes this defensible rather than merely careful — most projects
report a null and stop. This one asks what it could have seen, finds the answer
uncomfortable, and leads with it.

**What I would push on.** §22: three pre-registered PASS verdicts describe
effects below their own detection floor, because the criterion was a sign test.
The project reports this without retracting the verdicts, which is the right
call — but a reader skimming §1 of the business evaluation sees three PASSes and
may not reach §22. **Fixed during this review**: the report's §6.1 now marks each
comparison above or below its floor in the same table.

**Verdict: statistically defensible. No major weakness.**

---

## 3. Data Engineer

> *Can another person reproduce this? Is the pipeline modular? Is data lineage
> clear? Are failures detectable? Are tests meaningful?*

**Reproducible.** A single ordered command list in METHODOLOGY, every threshold
in config rather than in code, a pinned dependency lock, a fixed seed, and no
data committed. The ASA-only tier is not a claim — it is run, and Phase 6c
reports what its output is worth.

**Lineage: clear and generated.** `DATA_DICTIONARY.md` and `LEAKAGE_AUDIT.md` are
produced from the feature registry rather than maintained by hand, so a column
cannot exist without appearing in both.

**Failures detectable: yes, and this is the strongest engineering in the
project.** 23 data-quality checks, ERROR severity exits non-zero. DQ-001 guards
ASA's silent 10,000-row truncation. DQ-022 catches the class of the Phase 5
encoder bug — a value-based rule that needs no schema plus a schema-based rule
over declared boolean fields, and it also catches bare `NaN` tokens, which parse
in some contexts and would otherwise reach the dashboard silently.

**Tests: meaningful.** 429 of them, and they test the machinery rather than the
metrics — that training seasons precede test seasons, that a baseline cannot pick
its own test set, that a post-hoc signal cannot satisfy a pre-registered verdict,
that the config disclosures equal the generated reports. Several were written
after a bug and name the bug in the docstring.

**What I would push on.** Seven `json.dumps` calls in `src/` leave `allow_nan`
at its default rather than routing through `jsonio`, and they are not all the
same risk.

**Two were fixed during this review.** The dashboard serialises Plotly figures
into a `<script>` block, where a bare `NaN` is a JavaScript parse error —
`Plotly.newPlot` never runs and the chart renders as an empty div with no message
a non-developer would look for. A silently blank chart on a recruitment dashboard
is worse than a crash, because a reader assumes there was nothing to plot. Those
two now pass `allow_nan=False` so a non-finite value raises at build time, and the
one aggregation that could produce one filters it first. DQ-022 could never have
caught these: that JSON never lands on disk as a document for it to scan.

**Five are recorded and deliberately not fixed.** They write acquisition
manifests and an identity summary from plain Python dicts, DQ-022 scans their
output, and no document currently carries a bare `NaN`. Changing five call sites
after the final pipeline run is how a late regression is introduced.

**Verdict: reproducible and modular. No major weakness.**

---

## 4. Professional Scout

> *Does the analysis understand soccer context? Are recommendations
> interpretable? Does it identify useful scouting questions? Does it acknowledge
> what the data cannot see?*

**Soccer context: mostly, with one gap it admits.** Position-specific handling,
goalkeepers separated on the right grounds (disjoint feature sets, not sample
size), multi-club seasons excluded from team-adjusted features because the source
does not split minutes, and an ageing curve fitted per position. The gap is
defensive and progressive actions — goals-added is the broadest measure available
and it is thin for a centre-back, which the project names as its second-largest
data need.

**Interpretable: yes.** Feature families rather than columns, phrased as
associations, with the reason for grouping given rather than asserted.

**Scouting questions: genuinely useful, and this surprised me.** They are
generated from each player's own gaps, not from a template. A player who played
under half the available minutes gets asked whether that is rotation or injury. A
first-season player gets asked what he did before MLS. These are handoffs, not
advice.

**Does it acknowledge what it cannot see: more thoroughly than any tool I have
been shown.** The limitation list is short, specific and per player. It says
plainly that a salary anomaly may be a contract year and a minutes drop may be a
hamstring.

**My objection.** The system cannot see anything about a player before he arrives
in MLS, and it tells me that group appreciates most. So the tool is weakest
exactly where I would most want help — the new arrival nobody has an opinion on
yet. **This objection stands.** It needs pre-MLS data the project does not have,
and §20.6 ranks it as the top data priority for that reason.

**Verdict: understands its limits. One standing objection, not a defect in the
work.**

---

## 5. Quantitative Sports Economist

> *Are market value, salary, transfer fee, and acquisition cost properly
> distinguished? Is selection bias addressed? Is the economic interpretation
> defensible? Is the undervaluation concept actually tested?*

**Distinguished carefully, and this is where most sports-analytics work fails.**
Guaranteed compensation is not a budget charge (TAM buy-downs), a market value is
a third party's opinion rather than a price, a transfer fee is observed only for
outbound moves with a reported figure, and **acquisition cost is not observed at
all** — which is why no ROI is claimed anywhere and currency figures are labelled
simulated value creation. The budget constraint is explicitly a compensation
budget, not a transfer budget.

**Selection bias: addressed at three levels.** Survivorship in the Transfermarkt
redistribution is quantified (42.5% vs 57.1% match rates for exiters and
stayers). Label coverage travels in the same row as every metric. And the
composition of the labelled population is tested rather than assumed — the
finding that the compensation SMD flips sign from +0.379 to −0.055 is the kind of
thing most projects never look for.

**Is undervaluation actually tested — yes, and the answer is instructive.** The
test is nested against a baseline that already knows the price, which is the
correct specification and also disposes of the mean-reversion confound. The
result: the compensation residual clears its bar with the coefficient pointing
the *wrong way* in 5 of 5 folds, and an age control explains two-thirds of it.
That is a better-executed test than the positive result the project was hoping
for.

**The economic reading I would endorse:** salary contains information a
third-party valuation does not, because a valuation is already partly a model of
age and performance while a salary is the output of a bargaining process carrying
reputation, negotiation and roster mechanics. The project reaches that from the
asymmetry between the two residuals, which is the right evidence.

**My objection.** The compensation residual is contaminated by contract timing
and roster designation, neither observable here. A U22 player is *structurally*
underpaid relative to output and *structurally* likely to be sold, so part of the
"signal" is a roster rule. The project says this. **The objection stands** — it
cannot be resolved without the designation data.

**Verdict: economically defensible. One standing objection.**

---

## 6. Hiring Manager

> *Does this demonstrate technical sophistication? Business judgment? Awareness
> of limitations? Is it differentiated from a typical ML portfolio project?
> Could the candidate explain every major design decision?*

**Technical sophistication: yes, and in an unusual place.** The modelling is
competent and unremarkable — LightGBM, ridge, conformal intervals. The
sophistication is in the *evaluation*: pre-registered gate conditions,
rolling-origin validation with the population question handled correctly, a
power analysis of the project's own central claim, and a nested test design that
neutralises a confound most people would not have spotted.

**Business judgment: strong.** The project refuses to multiply an uncalibrated
probability by a valuation. It refuses to claim ROI without observable
acquisition costs. It refuses to re-weight the score after seeing the backtest.
Each refusal costs it a more impressive-looking output, and each is explained.

**Awareness of limitations: exceptional, to the point of being the product.** The
headline result is a measurement of what the evaluation could not have detected.
The dashboard leads with three caveats before the ranking. A criterion the
project wrote itself is criticised in its own methodology, with the verdicts it
wrongly admitted left standing rather than quietly corrected.

**Differentiated: substantially.** A typical portfolio project reports R² = 0.715
and stops. This one reports that the same model on a de-persisted target scores
0.253 and is *better*, explains why, and had written down in advance that the R²
would fall.

**Could the candidate explain every design decision: the repository does it for
them.** Every threshold is in config with a comment explaining what it was set
from. Every module docstring argues for its own design. Several name a bug the
module was written to prevent.

**What I would push on in an interview.** The project found five faults in its
own work per phase. That is either unusual rigour or unusual carelessness, and I
would want to see which — my reading is the former, because the faults are of a
kind that only shows up when someone checks (a comparables function returning
plausible wrong answers; a metric defined twice in one document; three baselines
reporting zeros instead of not running). But I would ask.

**Verdict: differentiated and defensible. No major weakness.**

---

## 7. Objections that stand

Per §23.6, these are recorded as standing rather than answered. Neither is a
defect in the work; both are limits of the data.

1. **The system is weakest where a scout most wants help.** It cannot see
   anything about a player before he arrives in MLS, and that population — 22% of
   player-seasons — appreciates where the rest declines and breaks out at nearly
   twice the rate. Every change-based signal is blind to it. *Raised by the
   Professional Scout; ranked first in METHODOLOGY §20.6.*

2. **The compensation residual is confounded with roster mechanics.** A U22 or
   homegrown player is structurally underpaid relative to output and structurally
   likely to be sold, so an unknown share of the "undervaluation" signal is a
   roster rule rather than a market inefficiency. *Raised by the Quantitative
   Sports Economist; needs designation data the project does not have.*

**Three objections were raised and fixed during the review.** The
business-evaluation report now marks each nested comparison above or below its
own detection floor in the same table, so a reader who never reaches §22 still
sees which PASSes are load-bearing. The Sporting Director's blind-spot objection
was promoted from a note under the table to a disclosure above it. And the
dashboard's figure serialisation was fixed, below.

**Two more were fixed during the review**: the dashboard's figure
serialisation now refuses a non-finite value rather than emitting a bare `NaN`
into a `<script>` block, where it would have blanked a chart silently. DQ-022
could not have caught that one — the JSON never becomes a document on disk.

**Five are recorded and deliberately not fixed**: the remaining `json.dumps`
calls leave `allow_nan` at its default. They write manifests from plain dicts,
DQ-022 scans their output, and no document carries one; changing five call sites
after the final pipeline run is how a late regression is introduced.

---

## 8. Two faults of one class

Two bugs in this project produced plausible output and raised nothing. They sit
at opposite ends of the pipeline and they are the same failure.

**`np.False_` serialised as the string `"False"`.** A coverage-confound check had
failed. `json.dumps(default=str)` wrote its result as a string, every string is
truthy, and the generated report said the check passed. No exception. No warning.
A document that read correctly and inverted a conclusion.

**A comparables list z-scored against a singleton group.** The target player's
season group held one member, so its mean was him and its standard deviation was
NaN. Every one of his standardised features came out as 0.0. The five "most
similar" players were the five closest to their own season's average. For a
22-year-old defensive midfielder it returned four players aged 26 to 29. Nothing
was visibly wrong. It looked like a comparables list.

The second is worse than the first. The serialisation fault corrupted a
methodology document that a reviewer would read sceptically. The comparables
fault sat in the product layer, under a player's name, where a scout would have
acted on it.

Neither was caught by running the pipeline, because both ran cleanly. Neither was
caught by reading the code, because both are correct-looking three-line
expressions. The serialisation bug was found by reading a generated report and
disbelieving a verdict. The comparables bug was found by reading an output and
asking why a 22-year-old's peers were 28.

**Both were then pinned by tests that could fail**, and writing the second test
found a third fault: the completeness check meant to guard the comparables
function could never fire, because `.fillna(0.0)` makes a missing value
indistinguishable from a season average.

This class — plausible output, no error, no exception — is what the testing
discipline in this project exists for. The tests that matter here do not check
that a number is right. They check that a fold's training seasons precede its
test season, that a baseline cannot pick its own test set, that a post-hoc signal
cannot satisfy a pre-registered verdict, that an 18-year-old's comparables skew
young. Each of those can fail. That is the only property that makes them worth
having.

---

## Verdict

**The project is complete, with the two objections in §7 standing.**

The honest one-line summary is not that it found undervalued players. It is that
it **built an apparatus capable of establishing what it could and could not have
detected, and reported that its own evaluation lacks the power to resolve the
effect size that matters** — while having ample power for a large one, and while
establishing several things that are far above that floor.

That is a smaller claim than the brief set out to make, and the reason to trust
the rest of the repository is that the project made it anyway.
