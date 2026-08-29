# SCOUTING_FRAMEWORK.md

**How to read a player report, what the model saw, and what it needs a human
to find out.**

Brief §37 ends with the sentence this framework exists to enforce: *the model
recommends players for investigation; it does not replace scouting.* Everything
below is arranged so the boundary between those two is visible on every page.

---

## What the model can see

Everything in the report comes from three sources and nothing else:

| Source | What it gives | Grain |
| --- | --- | --- |
| American Soccer Analysis | Minutes, goals added, xG/xA, passing, team context | Player × season |
| MLSPA (served through ASA) | Base salary and guaranteed compensation | Player × season, as of a dated release |
| Transfermarkt CC0 redistribution | Market valuations and transfer records | Dated observations, **59–80% coverage** |

Every feature is filtered to what was knowable at **1 February of the year after
the season** — the prediction date, validated against the MLSPA release calendar,
the Transfermarkt valuation calendar and the MLS transfer window. A feature that
could not have been known then is not in the model, and `LEAKAGE_AUDIT.md`
records the boundary column by column.

## What the model cannot see, ever

This list is short and it matters more than the list above.

- **Contract length, option years, release clauses, signing dates.** None of it
  exists in this project. A salary that looks anomalous may simply be a contract
  year.
- **Injuries and availability.** Minutes fall for two unrelated reasons and the
  model cannot tell a rotation decision from a hamstring.
- **Roster designations** — Designated Player, U22 Initiative, TAM, homegrown,
  international slot. Two are approximated from published budget figures and
  carry an `_estimated` suffix; the real designations are not available.
- **Defensive and progressive counting stats.** Tackles, interceptions,
  progressive carries and passes, pressures. ASA's goals-added is the broadest
  measure here and it is thin for defenders.
- **Anything before he arrived in MLS.** For a player in his first MLS season the
  model has one season of history and no trajectory at all.
- **Style, temperament, character, medical history, family situation, language,
  adaptability.** All of it.

---

## How to read the report

### PLAYER · CURRENT PROFILE

Observed facts. Age, position, minutes, share of available minutes, on-ball
value added per 90, compensation, market value where one exists.

**Watch the minutes share.** Per-90 rates on limited minutes are noisy, and the
model discounts them less than you would.

### MODEL

Four numbers, and each has a rule attached.

| Field | How to read it |
| --- | --- |
| **Projected market value at T+2** | Never without its interval. The point estimate alone misrepresents this model by a factor of four |
| **90% interval** | Calibrated — it contains the truth about 90% of the time — and wide. A factor of 8.7 is typical for market value |
| **Interval width factor** | *His* uncertainty, not the average. Above about 12 the interval carries no usable information and the board flags it |
| **Sale likelihood decile** | A **rank in tenths**. Never a percentage. The underlying score orders well and is not a probability (Brier skill +0.041) |
| **Opportunity Score percentile** | An **ordering**, not an expectation, not a currency. Under a different component weighting his position may move substantially — top-20 overlap across weightings is 0.38 |

### WHY THE MODEL LIKES HIM · RISKS

Feature-family contributions from the model's own arithmetic.

**Read them as associations.** *"The model associates age and career stage with a
higher predicted value for him"* is what the number supports. *"He is worth more
because he is young"* is not, and the model has no access to that claim.

**Read the family, not the column.** Contributions are grouped because the
feature matrix carries correlated columns — §19 measured variance inflation
severe enough that one column's share is not separable from its neighbours'.

### SCOUTING QUESTIONS

**This is the section that does the most work.** Each question is something the
model demonstrably cannot resolve and a scout demonstrably can, generated from
that player's own gaps rather than from a template.

They will always include contract situation and the reason behind his minutes
profile. They will additionally include his pre-MLS record if this is his first
season here, a rotation-or-injury question if he played under half the available
minutes, and a coverage question if no external valuation exists for him.

### DATA LIMITATIONS

Written per player, not generically — a limitation every player shares is one
nobody reads. It names whether the change-based signals are undefined for him,
whether he has a valuation at all, how wide his own interval is, and the
detection floor behind the whole ranking.

---

## Three things to hold in mind for every report

**1. The shortlist beats random and has not been shown to beat cheap.** An edge
smaller than 0.54 log points of market-value growth would not have been
detectable at this sample size, and the observed edge over a cheapest-players
rule is +0.04. Use the board to *generate* candidates, not to justify one.

**2. The players the board cannot rank are the cheaper ones.** 110 of 559 in the
most recent season have no external valuation, so three of the score's five
components are undefined for them and they never appear. For a search aimed at
undervalued players, that omission runs in the worst possible direction.

**3. First-season players are the most interesting and the least covered.** They
appreciate where the rest of the population declines (+0.101 against −0.148 mean
log growth) and break out at 28% against 16% — and every change-based signal in
this system is blind to all of them.

---

## What a good outcome looks like

Not "the model was right about his value." The intervals are too wide for that
to be a meaningful test on one player.

A good outcome is: **a scout spent a week on a player he would not otherwise
have looked at, and came back with an opinion the model could not have formed.**
The system's job is to choose whose week that is, and to be honest about how much
better than a coin flip that choice is.

---

*See DECISION_FRAMEWORK.md for the decision the system supports, MODEL_CARD.md
for intended use, and METHODOLOGY.md §21–22 for the power analysis behind the
detection floor.*
