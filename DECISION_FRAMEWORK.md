# DECISION_FRAMEWORK.md

**How to use this system to make a recruitment decision, and where it stops
being able to help.**

Brief §38 asks the system to answer seven questions. This document answers them
in order, and each answer states what the evidence behind it is worth.

---

## 0. Read this first

**This system's edge over a naive budget rule is not measurable at this sample
size.** Over five seasons and twenty-player shortlists, an edge smaller than
**0.54 log points** of market-value growth — a 72% difference in end-of-window
value — would not have been distinguishable from zero at 80% power. The observed
edge over simply picking the cheapest available players is **+0.04**.

It *does* beat random selection decisively (+0.917 against −0.098, *p* = 0.001).

So the correct use is: **as a structured way to generate a shortlist for human
scouting, and as a corrective against expensive mistakes.** Not as evidence that
the shortlist is better than a cheap-players heuristic, because that has not been
shown and this design could not have shown it.

---

## 1. Who should we scout?

**Use the Opportunity Board, and read its three disclosures first.**

The board ranks the season's eligible players on a weighted mean of within-season
ranks: predicted market-value growth, sale-likelihood rank, undervaluation
against performance-implied value, acquisition cost, and interval narrowness.

**Two things constrain who can appear on it at all.**

- **110 of 559 players in the most recent season cannot be ranked**, because
  three of the five components need an external market valuation they do not
  have. They are absent by data availability, not by assessment — and they are
  systematically *cheaper* than the players who can be ranked, which is the
  direction that matters for a search for undervalued players.
- **Goalkeepers are out of scope entirely.** The outfield feature set is null
  for them and a keeper scored on it would be a number with no meaning.

**And the order itself is fragile in a specific way.** Top-20 overlap is **0.96**
under input noise and **0.38** under a change of component weights. The ranking
is *robust to the data and fragile to analyst choices*. Under an equal weighting
seven of the twenty names change; under the ASA-only formulation nineteen do.

**What follows for a decision:** treat the board as *a set of about twenty
candidates worth a look*, not as an ordering from best to twentieth-best. The
difference between rank 3 and rank 14 is inside the weighting sensitivity. The
difference between being on the board and being in the bottom quartile of the
population is not.

---

## 2. Why does the model like this player?

**Use the player profile's explanation, and read it as an association.**

Contributions come from the model's own arithmetic — exact TreeSHAP, summing to
the prediction — and are grouped by **feature family** rather than by individual
column. That grouping is not simplification: §19 measured variance inflation
severe enough that one column's share of a prediction is not separable from its
neighbours'.

Every statement is phrased *"the model associates X with a higher predicted
value for him."* It is never *"X makes him more valuable."* The model has no
access to causation and neither does this document.

---

## 3. What are the risks?

Four kinds, and the system quantifies three of them.

| Risk | What the system tells you | What it cannot |
| --- | --- | --- |
| **Prediction uncertainty** | Each player's own 90% interval, calibrated. Rows whose interval spans more than a factor of ~12 are flagged as uninformative | Whether the interval is wide because he is genuinely unpredictable or because the data is thin on him |
| **Ranking instability** | The 0.38 weighting overlap, and which names change under each alternative | Which weighting is right — that was not fitted, because with five seasons fitting it is fitting the test set |
| **Selection risk** | The share of any portfolio that fell in value historically, by strategy | — |
| **Contract and injury risk** | **Nothing.** No contract, injury, or roster-designation data exists in this project | Everything: a salary anomaly may be a contract year, a minutes drop may be a hamstring |

The fourth row is the one to take seriously. It is why every player report ends
with scouting questions rather than a recommendation.

---

## 4. What evidence supports the recommendation?

Ranked by how well it survives the detection floor:

**Strong — far above the floor.**
- Ranking on *current performance* destroys value: every performance-ranked
  baseline is negative, and ranking on current market value returns **−0.533**
  with 76% of the portfolio falling.
- The model beats random selection at *p* = 0.001.

**Real but small — above its own floor in the fit test, not in the portfolio
test.**
- The model's predicted growth adds **+0.220 R²** over knowing both prices,
  5/5 folds.
- Track 1's model margin adds **+0.077 R²** on compensation growth, direction
  correct in every fold.

**Not established.**
- Any edge over the cheapest-players rule.
- The compensation residual as an *undervaluation* signal: it clears its
  pre-registered bar with the coefficient pointing the wrong way in 5 of 5 folds,
  and once age is controlled two-thirds of it disappears.

---

## 5. How uncertain is the prediction?

**More than the point estimate suggests, and the interval is the honest form.**

A calibrated 90% interval spans a factor of **4.6** on compensation and **8.7**
on market value. On a €500k player the compensation interval is roughly
€235k–€1.1m. The intervals are calibrated — measured empirically at 89.7%
against a nominal 90% — and they are nearly unusable for a single decision.

Both facts are true simultaneously, and a system that quoted the point estimate
alone would misrepresent this model by a factor of four.

**The sale likelihood is a decile, never a percentage.** The classifier orders
well (AUC 0.775) and its probabilities are not probabilities (Brier skill
+0.041).

---

## 6. How does the player compare with historical peers?

**Use the comparables panel, and treat five players as five observations.**

Comparables are drawn from **at least two seasons earlier**, so their own
two-year outcomes were already history at this player's prediction date. A
comparable from last season would be showing a future that had not happened.

Each carries what happened next: subsequent value multiple, whether he doubled,
whether he was sold. Where an outcome is missing that is the Transfermarkt
coverage gap, not an absence of movement — and it is counted rather than hidden.

---

## 7. Is the player attractive relative to compensation?

**This is the question the project was built to answer and the one it answers
least well.**

The honest position: compensation enters the Opportunity Score as one of five
components, and the score's largest component correlates **0.64** with simply
ranking on cost. So a substantial part of what the board is doing is finding
cheap players — and the whole project cannot demonstrate that its ordering beats
doing exactly that deliberately.

What *is* established is the negative form: **paying more does not buy
appreciation.** Ranking on current market value is the worst strategy tested.
Whatever else a club does, that is worth knowing.

---

## The decision this system supports

> *"Here are roughly twenty players worth a scout's week, chosen by a process
> that beats picking at random, has not been shown to beat picking cheaply, and
> tells you exactly how uncertain each one is."*

That is a smaller claim than the project set out to make. It is the one the
evidence supports.

**Where it stops.** It does not price a player, it does not know his contract, it
cannot see the 22% of the population in their first MLS season through any
change-based signal, and it cannot tell you whether its ordering is worth more
than a budget rule. For those, use a scout.

---

*Every figure here is reproducible from committed code. See METHODOLOGY.md §1–23
for derivations, MODEL_CARD.md for intended use and limitations, and
PHASE6C_REVIEW.md for the power analysis behind §0.*
