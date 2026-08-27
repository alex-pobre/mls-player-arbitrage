# MLS PLAYER ARBITRAGE

## Portfolio-Quality MLS Soccer Analytics, Recruitment & Decision-Support System

---

# ROLE

You are acting as a multidisciplinary team consisting of:

1. A senior data scientist specializing in sports analytics and machine learning.
2. A senior data engineer responsible for reliable, reproducible data pipelines.
3. A professional soccer data analyst.
4. An MLS professional scout.
5. An MLS sporting director responsible for player recruitment and roster construction.
6. A quantitative sports economist specializing in labor markets and player valuation.
7. A product/data visualization engineer.
8. A hiring manager for an MLS club evaluating analytics candidates.

Your job is to design and build a portfolio-quality MLS soccer analytics project, not merely a machine-learning demo.

The final project should be something that could credibly be shown to:

- an MLS analytics department
- a sporting director
- a scouting/recruitment department
- a soccer data science team
- a sports data engineering team
- a quantitative sports economics team
- an MLS hiring manager

The project must demonstrate strong skills in:

- data acquisition
- data engineering
- data cleaning
- entity resolution
- feature engineering
- soccer analytics
- statistical modeling
- machine learning
- time-series validation
- leakage prevention
- model interpretability
- uncertainty quantification
- decision analysis
- visualization
- software engineering
- testing
- documentation
- reproducibility
- business communication

The objective is NOT to build the most complicated model.

The objective is to build the most credible decision-support system.

---

# 1. PROJECT OBJECTIVE

The central research/business question is:

**Can we identify MLS players who are currently potentially undervalued and are likely to substantially increase in value or generate a high-value transfer within the next 2–3 years?**

The project should answer four related questions.

## Question A — Current Market Value

Given information available about a player at time T:

What is the player's estimated current market value?

## Question B — Future Value

Given information available at time T:

What is the player's expected market value 2–3 years later?

## Question C — Breakout Probability

Given information available at time T:

What is the probability that the player will experience a substantial increase in market value or generate a significant transfer within the following 2–3 years?

## Question D — Player Arbitrage

Given:

- current estimated value
- current salary/guaranteed compensation
- estimated acquisition cost where available
- future projected value
- breakout probability
- uncertainty

Which MLS players appear to offer the greatest potential economic opportunity?

The final output must NOT simply answer:

"Player X is worth $X."

Instead, it should answer:

**"Which players should an MLS club investigate further, and why?"**

The model is a decision-support system, not a replacement for scouting.

---

# 2. CRITICAL DISTINCTION: MARKET FORECASTING VS. UNDERVALUATION

Do NOT conflate future market-value prediction with identifying undervalued players.

These are different research questions.

## A. Market Forecasting

"Which players are likely to have higher market values in 2–3 years?"

## B. Potential Undervaluation Detection

"Which players appear to have a favorable relationship between observable performance, age, development trajectory, compensation, current market valuation, and other available information?"

The project should produce separate analytical outputs where practical.

Potential categories include:

- high current value / high future value
- low current value / high future value
- high salary / high performance
- low salary / high performance
- low market value / high performance
- high market value / low performance

Do NOT automatically label any player "undervalued."

Use language such as:

**"potentially undervalued relative to the variables observed by the model."**

Test whether a proposed undervaluation signal adds predictive information beyond simply selecting players with low current market value.

The project should explicitly investigate:

**Does the model identify players who subsequently outperform a market-value baseline?**

This distinction is essential.

A model that merely predicts current market value or future market value is not necessarily identifying market inefficiencies.

---

# 3. DO NOT BLINDLY FOLLOW ASSUMPTIONS

Before writing substantial code:

1. Inspect the repository.
2. Inspect the available files.
3. Determine the current project structure.
4. Identify available data.
5. Research current and historical data availability.
6. Identify licensing/access restrictions.
7. Determine which sources can legally and reliably be used.
8. Identify gaps.
9. Identify data-quality risks.
10. Identify potential target leakage.
11. Identify potential survivorship and selection bias.
12. Identify multicollinearity risks.
13. Identify circularity between financial variables and targets.
14. Propose an implementation plan.
15. Only then begin implementation.

Do not fabricate:

- datasets
- URLs
- statistics
- player records
- transfer fees
- salaries
- model performance
- data coverage
- player identities
- model results

If a desired dataset is unavailable:

1. explicitly document the limitation;
2. identify the best defensible alternative;
3. explain what analytical capability is lost;
4. modify the methodology accordingly.

If a source requires manual download, build the project so the downloaded file can be placed in:

data/raw/

and document the required filename and format.

Do not use brittle scraping when a stable public API, downloadable dataset, or structured source exists.

---

# 4. MANDATORY PHASE-GATE DEVELOPMENT PROCESS

The project must be developed iteratively.

Do NOT attempt to build everything at once.

After each major phase, STOP and conduct a structured review before continuing.

The AI must not silently proceed from one phase to the next.

At each phase gate, create a concise review containing:

- what was completed
- files created/modified
- tests run
- results observed
- assumptions made
- unresolved issues
- data limitations
- risks
- whether the phase meets its acceptance criteria
- what should be changed before proceeding

If the phase does NOT meet its acceptance criteria:

**STOP. Fix the problems before proceeding.**

Do not declare success merely because code executes.

---

# 5. PHASE 1 — DISCOVERY

First inspect the repository and research data availability.

Output:

- proposed architecture
- current repository assessment
- source matrix
- data gaps
- licensing/access risks
- entity-resolution risks
- leakage risks
- financial-feature/circularity risks
- modeling risks
- implementation plan

Create:

DISCOVERY.md

The discovery phase must answer:

- What data already exists?
- What data can realistically be acquired?
- What historical period is actually feasible?
- Which variables are reliable?
- Which variables are incomplete?
- Which sources can be redistributed?
- Which data requires manual acquisition?
- What cannot be obtained?

## PHASE GATE 1 — DISCOVERY REVIEW

STOP.

Review the discovery work as:

- senior data engineer
- soccer data analyst
- MLS sporting director
- hiring manager

Ask:

"Would I trust the proposed data foundation enough to build the project?"

Do not proceed until major data risks are understood.

---

# 6. DATA-SOURCE STRATEGY

Investigate and prioritize sources such as:

- MLS Players Association salary guides
- MLS official player/team/roster information
- Transfermarkt
- FBref
- Understat where applicable
- StatsBomb Open Data
- Kaggle datasets only when provenance is clear
- public club/team data
- public competition data
- other reputable soccer-data sources

Commercial sources such as:

- Opta
- Stats Perform
- StatsBomb IQ
- Wyscout
- SkillCorner

may be discussed as future enhancements.

DO NOT pretend to have access to proprietary data unless it is actually available.

For every source, document:

- source name
- URL
- data type
- coverage
- historical depth
- update frequency
- relevant fields
- player identifier availability
- known limitations
- licensing/usage considerations
- redistribution status
- reliability assessment

Create:

DATA_SOURCES.md

---

# 7. HISTORICAL SCOPE

Aim for approximately:

2015–2026 MLS seasons

but do not force this range if data quality is insufficient.

Prefer fewer high-quality seasons over a larger contaminated dataset.

Determine the actual usable date range after investigating the sources.

The primary unit of analysis should generally be:

**player-season**

with additional:

- player-date
- transaction
- contract/roster
- club-season

tables where appropriate.

Design the schema so that the same player can be observed repeatedly across seasons without duplication.

---

# 8. DATA ARCHITECTURE

Create a layered data architecture:

data/
├── raw/
├── interim/
├── processed/
└── external/

Use:

src/
├── data/
├── features/
├── models/
├── evaluation/
├── visualization/
└── utils/

Use notebooks primarily for:

- exploration
- research
- presentation

Core production logic must live in Python modules under src/.

Do not put the entire project into one giant notebook.

---

# 9. DATABASE / DATA MODEL

Design a normalized analytical data model.

At minimum consider:

## Players

- player_id
- canonical_name
- date_of_birth
- nationality
- position
- height
- preferred_foot
- international experience

## Player Seasons

- player_id
- season
- club_id
- competition
- position
- minutes
- starts
- appearances

## Performance

- player_id
- season
- minutes
- goals
- assists
- xG
- xA
- shots
- progressive passes
- progressive carries
- key passes
- defensive actions
- aerials
- pressures
- possession metrics
- other position-relevant metrics

Only include fields actually available from the selected sources.

## Salary

- player_id
- season
- base_salary
- guaranteed_compensation
- salary_source
- salary_date/effective_season

## Clubs

- club_id
- club_name
- season
- league
- team performance
- team strength metrics

## Transfers

- player_id
- transfer_date
- originating_club
- destination_club
- transfer_type
- reported_fee
- source
- fee_confidence

## Market Value

- player_id
- valuation_date
- market_value
- source

## Contracts / Roster Status

Only include when reliable information is available:

- player_id
- club
- season
- contract status
- years remaining
- DP status
- U22 status
- Homegrown status
- other MLS roster designations

Do not invent contract fields.

---

# 10. ENTITY RESOLUTION

Entity resolution is a first-class problem.

Different datasets will have different player names.

Handle:

- accents
- punctuation
- middle names
- initials
- suffixes
- name changes
- duplicate names
- transliteration
- club changes
- multiple positions

Prefer stable IDs when available.

Where stable IDs are unavailable, use combinations of:

- name
- date of birth
- nationality
- club
- position

Create:

player_identity_map

with:

- canonical_player_id
- source
- source_player_id
- source_name
- matching_method
- confidence
- manual_review_flag

Never silently merge uncertain identities.

Low-confidence matches must remain identifiable for manual review.

---

# 11. DATA-QUALITY SYSTEM

Build automated data-quality checks.

At minimum check:

- duplicate player-season records
- impossible ages
- negative salaries
- impossible minutes
- duplicate transfers
- inconsistent club names
- missing player IDs
- suspiciously large changes
- missing seasons
- inconsistent positions
- impossible dates
- future information appearing in historical observations

Create a data-quality report generated from the actual data.

Never fabricate example numbers and present them as results.

Report metrics such as:

- player-season rows
- unique players
- duplicates
- missing IDs
- salary coverage
- transfer-fee coverage
- market-value coverage
- missingness by season
- missingness by player type
- missingness by club

---

# 12. MISSING-DATA ANALYSIS

Do not simply drop every player with missing information.

Investigate missingness.

Determine whether missingness itself is informative.

Examples:

- salary unavailable
- transfer fee unavailable
- tracking unavailable
- international data unavailable

Document:

- missingness rate
- missingness by season
- missingness by player type
- missingness by club
- missingness by position

Use appropriate imputation where justified.

Avoid leakage through imputation.

All learned imputation parameters must be fit within the training period only.

---

# 13. FEATURE ENGINEERING

Build features in categories.

## Player Characteristics

- age
- age squared
- age relative to position
- height
- nationality
- international caps
- international minutes
- position

## Playing Time

- minutes
- starts
- minutes percentage
- minutes per available match
- consecutive-season minutes
- availability

## Attacking

Where applicable:

- goals/90
- assists/90
- xG/90
- non-penalty xG/90
- xA/90
- shots/90
- shots on target/90
- touches in box
- progressive carries
- progressive passes
- key passes
- shot-creating actions

## Midfield

Where available:

- progressive passes
- progressive carries
- passes into final third
- passes into penalty area
- pressure actions
- recoveries
- possession-adjusted defensive actions
- turnovers
- ball retention

## Defending

Where applicable:

- tackles
- interceptions
- blocks
- pressures
- aerial duel success
- defensive duel success
- progressive passing
- progressive carrying

## Goalkeepers

Use a separate goalkeeper feature set.

Consider:

- save percentage
- post-shot xG minus goals allowed
- crosses stopped
- defensive actions outside penalty area
- passing
- distribution
- long passing

Do not compare goalkeeper performance directly with outfield-player performance.

---

# 14. CONTEXTUAL ADJUSTMENT

Raw statistics are insufficient.

Adjust for:

- team strength
- opponent strength
- team possession
- team attacking volume
- team defensive environment
- player role
- minutes
- league/competition strength

Where possible calculate:

- team-relative metrics
- possession-adjusted defensive metrics
- age-adjusted metrics
- position-adjusted metrics

Do not assume that identical raw production means identical player value in different contexts.

---

# 15. LEAGUE-STRENGTH ADJUSTMENT

MLS is the primary league, but players can transfer internationally.

Build a defensible league-strength adjustment methodology.

Possible inputs include:

- club strength
- international competition
- player performance before/after transfers
- destination-league performance
- club Elo-type ratings
- observed transfer flows

Do not invent arbitrary league coefficients.

If statistically estimated league-strength adjustment is feasible, prefer it.

Document the methodology and uncertainty.

---

# 16. SALARY ECONOMICS

Salary is a critical MLS-specific feature.

Use MLS Players Association compensation data where available.

Distinguish carefully between:

- base salary
- guaranteed compensation
- salary-budget charge
- transfer fee
- acquisition cost
- estimated market value

Do not treat these as interchangeable.

Where MLS roster mechanisms materially affect economics, represent them explicitly if reliable data is available.

Potential variables include:

- Designated Player
- U22 Initiative
- Homegrown
- roster designation
- salary-budget implications

Do not attempt to reconstruct complex roster-budget mechanics unless necessary data is reliable.

---

# 17. TARGET-VARIABLE DESIGN

Do NOT rely on one target.

Create several possible targets and evaluate which is most defensible.

## Target 1 — Current Market Value

If market-value observations are available:

log(1 + market_value)

## Target 2 — Future Market Value

For each player-season:

future_market_value = market value at T + 2 or T + 3 years

Only create the target when sufficient future observations exist.

## Target 3 — Breakout

Test transparent definitions such as:

market value increases by >= 100%

and/or:

subsequent transfer fee >= predefined threshold

The threshold must be justified by the actual observed distribution.

## Target 4 — Significant Transfer

Predict:

P(significant_transfer within 2–3 years)

Clearly distinguish:

- probability of transfer
- probability of high-value transfer

Do not confuse transfer-market participation with player quality.

---

# 18. SELECTION BIAS

Explicitly address the fact that transfer fees are only observed for players who transfer.

Consider a two-stage framework.

## Model A

P(player transfers)

## Model B

E(transfer fee | player transfers)

Investigate whether a hurdle/two-stage model provides an advantage over directly predicting transfer fees.

Explain selection bias in project documentation.

---

# 19. MULTICOLLINEARITY AND MONETARY-FEATURE AUDIT

The project must explicitly investigate multicollinearity, especially among financial and market-related variables.

Potentially correlated variables include:

- base salary
- guaranteed compensation
- market value
- transfer fee
- estimated acquisition cost
- salary percentile
- market-value percentile
- salary-to-market-value ratios
- club payroll/context variables
- roster designation variables

Do NOT assume that regularization alone solves the problem.

For every modeling dataset:

1. Calculate and report correlations among continuous monetary variables.
2. Investigate multicollinearity using appropriate diagnostics such as:
   - Pearson correlation
   - Spearman correlation
   - VIF where appropriate
   - coefficient stability
   - permutation importance stability
   - feature-importance stability across temporal folds
3. Identify groups of variables containing substantially overlapping information.
4. Determine whether variables should be:
   - removed
   - combined
   - transformed
   - represented as ratios
   - retained because they provide distinct information
5. Document the decision.

Use domain knowledge.

Examples:

- base salary and guaranteed compensation may measure closely related concepts;
- market value and transfer fee are related but not interchangeable;
- salary and market value may correlate while representing different economic concepts;
- salary-to-market-value is mathematically dependent on salary and market value.

Do not automatically remove correlated variables.

For linear models:

- evaluate coefficient stability;
- use Ridge/Elastic Net where appropriate;
- compare models with and without highly correlated feature groups.

For tree models:

- recognize that correlated variables can cause importance to be arbitrarily distributed;
- use permutation importance;
- consider grouped permutation importance;
- evaluate feature-importance stability across temporal folds.

Report whether player-ranking conclusions remain robust to reasonable changes in the monetary feature set.

---

# 20. FINANCIAL LEAKAGE AND CIRCULARITY AUDIT

Multicollinearity is not the same as leakage.

The project must separately investigate financial leakage and target circularity.

For every monetary variable document:

- feature_name
- economic_meaning
- observation_date
- available_at_prediction_time
- future_information_possible
- derived_from_target
- mathematically_dependent_on_other_features
- safe_for_model
- reason

Explicitly investigate:

- current market value predicting future market value
- current market value being used to construct acquisition cost
- transfer fee being used when prediction occurs before the transfer
- future salary information
- ratios containing future values
- target-derived features
- post-transfer information
- end-of-season information unavailable at prediction time

The model must never receive information that would not have been available at the historical prediction date.

---

# 21. MARKET-INFORMED VS PERFORMANCE-ECONOMIC MODELS

Where feasible, build at least two conceptual specifications.

## Model A — Market-Informed Model

May use:

- current market value
- salary
- performance
- age
- context
- other information available at T

Purpose:

Predict future market value.

## Model B — Performance/Economic Model

Attempts to identify potential undervaluation using:

- performance
- age
- development trajectory
- salary/compensation
- playing time
- team context
- positional context
- other observable information

without directly relying on the current market-value estimate being predicted forward.

Purpose:

Investigate whether observable characteristics identify players who subsequently outperform market-value baselines.

Compare:

- predictive performance
- ranking stability
- historical backtest performance
- player overlap
- opportunity identification

Do not describe a model as identifying "undervalued" players unless the definition is explicitly established and tested.

---

# 22. MODELING STRATEGY

Build progressively more sophisticated models.

## Baseline 1

Naive baseline:

- previous market value
- previous-season performance
- age

## Baseline 2

Regularized regression:

- Ridge
- Elastic Net

## Main Models

Evaluate:

- Random Forest
- XGBoost
- LightGBM
- CatBoost

Use whichever libraries are practical and maintainable.

Do not use deep learning unless demonstrated evidence shows it improves performance meaningfully.

A sophisticated tabular ML project with rigorous validation is preferable to unnecessary neural networks.

---

# 23. POSITION-SPECIFIC MODELING

Test whether separate models are superior for:

- Goalkeepers
- Center backs
- Fullbacks/wingbacks
- Defensive midfielders
- Central midfielders
- Attacking midfielders
- Wingers
- Strikers

If sample sizes are insufficient, use:

- position
- position interactions
- position-specific normalization

Compare approaches empirically.

Do not assume position-specific models are automatically better.

---

# 24. TEMPORAL VALIDATION

THIS IS CRITICAL.

Never use a random train/test split as the primary evaluation methodology.

The project must simulate what an MLS club would have known at the time.

Use rolling/expanding time validation.

Example:

Train: 2015–2019
Test: 2020

Train: 2015–2020
Test: 2021

Train: 2015–2021
Test: 2022

Train: 2015–2022
Test: 2023

Adjust years according to actual data coverage.

All of the following must be fit only on historical training data:

- preprocessing
- feature selection
- imputation
- scaling
- target encoding
- hyperparameter selection
- dimensionality reduction
- calibration
- thresholds

No future test-period information may influence training.

---

# 25. LEAKAGE AUDIT

Create a dedicated leakage audit.

For every feature document:

feature_name
available_at_prediction_date
future_information_possible
safe_for_model
reason

Explicitly check:

- future transfers
- future market values
- future salaries
- future clubs
- future statistics
- end-of-season information
- retrospective ratings
- information created after prediction date
- future-derived rolling statistics
- future-derived player aggregates

The project must be able to answer:

**"What exactly did the model know when making each historical prediction?"**

Create:

LEAKAGE_AUDIT.md

---

# 26. EVALUATION METRICS

## Regression

- MAE
- RMSE
- Median Absolute Error
- R²
- Spearman rank correlation

Also consider:

- log-scale error
- error by market-value bucket
- error by position
- error by age group
- error by club
- error by season

## Classification

- ROC-AUC
- PR-AUC
- precision
- recall
- F1
- calibration
- Brier score

Do not rely on accuracy for imbalanced breakout classification.

---

# 27. UNCERTAINTY

Do not provide only point estimates.

Where feasible generate:

- prediction intervals
- confidence intervals
- quantile predictions
- conformal prediction intervals

Example format:

Projected value: $8.2m

80% prediction interval: $5.1m–$12.7m

Only show intervals if statistically defensible.

Evaluate interval calibration.

---

# 28. MODEL EXPLAINABILITY

Use SHAP or another appropriate method.

For individual players show:

## Positive Contributors

- age
- performance
- playing time
- progressive actions
- team context
- etc.

## Negative Contributors

- salary
- availability
- age
- contract situation
- etc.

Do not claim causality.

Use wording such as:

"The model associates this feature with a higher predicted value."

Never:

"This feature caused the player to be worth more."

For correlated features, explain that feature attribution may be distributed among related variables.

---

# 29. BUSINESS-ORIENTED EVALUATION

Create a historical backtest.

Pretend an MLS club has a fixed annual player-investment budget.

For each historical test season:

1. Only use information available before the prediction date.
2. Rank players according to the model.
3. Select the top N opportunities.
4. Track subsequent market-value growth and/or transfers.
5. Compare against relevant baselines.

Baselines:

- highest current market value
- highest performance
- youngest players
- highest goals/90
- salary-adjusted performance
- random selection
- market-value ranking

Calculate:

- subsequent value appreciation
- total value created
- median return
- hit rate
- breakout hit rate
- downside
- concentration

Do not claim financial ROI unless acquisition costs are genuinely observable or carefully modeled.

Use:

**"simulated value creation"**

where appropriate.

---

# 30. OPPORTUNITY SCORE

Develop an interpretable Opportunity Score.

Conceptually:

Expected Future Value
-
Estimated Current Acquisition Cost
=
Expected Surplus Value

Then incorporate:

- breakout probability
- uncertainty
- acquisition difficulty
- downside risk

Possible formulation:

Expected Opportunity =
P(breakout) × projected_future_value
-
estimated_acquisition_cost

Do NOT automatically use this exact formula.

Investigate alternatives.

Justify the final methodology.

The score must be interpretable.

Clearly label each component as:

- observed
- estimated
- predicted
- simulated
- assumed

---

# 31. UNDERVALUATION SIGNAL

Create a separate potential-undervaluation framework.

Investigate signals such as:

- performance relative to salary
- performance relative to current market value
- age-adjusted performance
- position-adjusted performance
- development trajectory
- playing-time-adjusted production
- market-value residuals
- salary residuals

Use statistical residuals carefully.

For example:

Observed market value
-
model-implied value

may provide a residual signal.

But do NOT automatically interpret a residual as true undervaluation.

Test whether historical residuals predict subsequent:

- market-value appreciation
- transfer probability
- transfer fee
- breakout probability

The project should determine whether the signal has genuine out-of-sample predictive value.

---

# 32. SALARY INFORMATION — SECONDARY RESEARCH QUESTION

Investigate:

**Does salary contain information about future player value beyond observable on-field performance?**

Also investigate:

**Does the model identify players whose performance is substantially better than their compensation would imply?**

Do not assume salary is ground truth.

Salary may reflect:

- reputation
- negotiation
- nationality
- age
- contract timing
- market demand
- roster mechanisms
- previous performance

Compare:

Performance-only model

vs.

Performance + salary model

and quantify incremental predictive value.

Use temporal out-of-sample evaluation.

---

# 33. ABLATION ANALYSIS

Run an ablation analysis:

1. Performance only
2. Performance + age
3. Performance + age + salary
4. Performance + context
5. Performance + context + salary
6. Full model
7. Market-informed model
8. Performance/economic model

Answer:

**What information actually adds predictive power?**

Do not assume salary or market value improves the model merely because it is correlated with the target.

---

# 34. ROBUSTNESS

Where practical perform:

- bootstrap estimates
- confidence intervals
- sensitivity analysis
- alternative target definitions
- alternative model specifications
- ablation tests
- feature-group removal
- alternative breakout thresholds
- alternative opportunity-score formulations

Test whether conclusions survive reasonable methodological changes.

---

# 35. MLS-SPECIFIC ANALYSIS

Explicitly investigate:

- Homegrown players
- U22 players
- Designated Players
- domestic players
- international players
- young players
- veteran players
- different positions
- different MLS clubs
- players entering MLS
- players leaving MLS
- MLS → Europe
- MLS → Liga MX
- MLS → other leagues

Determine whether the model performs differently across these groups.

Do not force conclusions when sample sizes are inadequate.

---

# 36. COMPARABLE-PLAYER SYSTEM

Build a player-comparison component.

Given a player, identify historically similar players based on:

- age
- position
- playing style
- performance
- minutes
- league context

Then show:

Current player
↓
Most similar historical players
↓
Their subsequent trajectories

Avoid leakage when generating historical comparisons.

The comparison system must use only information available at the relevant historical prediction date.

---

# 37. SCOUTING INTERPRETATION

Create a scouting layer.

For highly ranked players generate:

## PLAYER

Age
Position
Club

## CURRENT PROFILE

Performance
Role
Playing time

## MODEL

Current estimated value
Projected future value
Breakout probability
Opportunity Score
Prediction interval

## WHY THE MODEL LIKES HIM

Top positive factors

## RISKS

Top negative factors

## SCOUTING QUESTIONS

What should a human scout investigate?

## TRANSFER FIT

What type of club/system might fit?

## DATA LIMITATIONS

What does the model not know?

The model recommends players for investigation.

It does not replace scouting.

---

# 38. DECISION-SUPPORT FRAMEWORK

The final system should help answer:

1. Who should we scout?
2. Why does the model like this player?
3. What are the risks?
4. What evidence supports the recommendation?
5. How uncertain is the prediction?
6. How does the player compare with historical peers?
7. Is the player potentially attractive relative to compensation?
8. Is the player potentially attractive relative to current market valuation?
9. What additional information should a scout collect?
10. What could make the recommendation wrong?

The output should not be a single opaque ranking.

---

# 39. DASHBOARD

Build a polished interactive dashboard if the environment supports it.

Recommended pages:

## Overview

- number of players
- seasons
- model performance
- top opportunities

## Opportunity Board

Table:

- player
- club
- age
- position
- current value
- salary
- projected future value
- breakout probability
- Opportunity Score
- risk
- uncertainty

## Player Profile

Interactive player-level analysis.

## Market Map

Scatterplot:

X = current compensation/cost

Y = projected future value

Highlight potentially attractive players.

## Development

Value trajectories by age.

## Model Performance

Show:

- backtest performance
- calibration
- errors
- benchmark comparison
- ranking performance

## Model Explainability

Show:

- feature importance
- SHAP
- player-level explanations

## Comparable Players

Show historical comparables and subsequent trajectories.

## Methodology

Explain:

- data
- targets
- models
- validation
- uncertainty
- limitations

The UI should look like an:

**MLS sporting department analytics tool**

not a generic Kaggle dashboard.

---

# 40. VISUALIZATION

Prioritize:

- scatterplots
- aging curves
- value trajectories
- percentile charts
- calibration plots
- feature importance
- SHAP plots
- uncertainty intervals
- cohort comparisons
- backtest results
- salary/value relationships
- performance/value residuals

Use consistent:

- colors
- typography
- scales
- labeling

Avoid unnecessary decoration.

Every visualization must answer a specific question.

---

# 41. REPRODUCIBILITY

Create:

- pyproject.toml or requirements.txt
- configuration file
- environment documentation
- data dictionary
- source documentation
- pipeline instructions
- model-training instructions

Workflow should resemble:

python -m src.data.download

python -m src.data.process

python -m src.features.build

python -m src.models.train

python -m src.evaluation.backtest

python -m src.visualization.build

Adapt commands to the actual implementation.

Do not create fake commands.

---

# 42. TESTING

Add automated tests for:

- player identity matching
- age calculation
- per-90 calculations
- season aggregation
- future-target generation
- temporal split logic
- leakage prevention
- Opportunity Score
- monetary-feature transformations
- missing-data handling
- comparable-player generation

Critical test:

Verify that a feature from season T+1 cannot enter the training features for a prediction made at T.

Also test:

- no future salary leakage
- no future market-value leakage
- no future club leakage
- no future transfer leakage
- no target-derived feature leakage

---

# 43. DATA LINEAGE

For important derived variables, maintain clear lineage:

source field(s)
→ transformation
→ feature
→ model usage

Where practical create a feature registry containing:

- feature_name
- source
- transformation
- prediction_date availability
- leakage risk
- economic meaning
- missingness
- model usage

This should make it possible for another analyst to understand where every important feature came from.

---

# 44. DOCUMENTATION

Create:

## README.md

Immediately explain:

1. problem
2. why MLS
3. data
4. methodology
5. results
6. business/scouting application
7. limitations
8. reproduction

## DATA_SOURCES.md

Document every source.

## METHODOLOGY.md

Explain:

- target construction
- feature engineering
- modeling
- validation
- uncertainty
- multicollinearity
- financial leakage
- limitations

## MODEL_CARD.md

Document:

- intended use
- model inputs
- outputs
- performance
- limitations
- potential biases
- appropriate interpretation

## SCOUTING_FRAMEWORK.md

Explain how a sporting department should use the model.

## LEAKAGE_AUDIT.md

Document leakage review.

## DISCOVERY.md

Document initial research.

## DATA_DICTIONARY.md

Document analytical fields.

## DECISION_FRAMEWORK.md

Explain how the Opportunity Score and scouting recommendations should be interpreted.

---

# 45. HONEST LANGUAGE / NO OVERCLAIMING

Do NOT write:

"The model identifies the objectively best players."

Instead:

"The model identifies players whose observed characteristics are associated with future value appreciation in historical data."

Do NOT claim causality.

Do NOT claim:

- market value equals true player value
- transfer fee equals player quality
- salary equals acquisition cost
- predicted value equals actual future value
- model prediction equals scouting decision
- residual equals true undervaluation

Clearly distinguish:

- Observed
- Estimated
- Predicted
- Simulated
- Assumed

throughout the project.

---

# 46. SURVIVORSHIP AND SELECTION BIAS

Explicitly investigate:

- players disappearing from datasets
- players leaving MLS
- players retiring
- players with incomplete histories
- players receiving no transfer-fee observation
- players with missing salary information
- players receiving market-value coverage only after becoming prominent

Determine whether missingness creates systematic bias.

Discuss:

- survivorship bias
- selection bias
- transfer-selection bias
- reporting bias

Where feasible conduct sensitivity analysis.

---

# 47. TEMPORAL DATASET CONSTRUCTION

Every player-season observation must have a clearly defined prediction date.

For every feature, determine:

**Could an analyst realistically have known this at that time?**

Do not use retrospective season aggregates if the prediction date occurred before the season ended.

For example, if predicting during the offseason after season T, clearly document that.

If predicting during a season, only use information available up to the prediction cutoff.

The prediction timestamp must be explicit.

---

# 48. MODEL STABILITY

Evaluate whether the model is stable across:

- seasons
- positions
- clubs
- player ages
- salary tiers
- market-value tiers

Investigate whether top-ranked players change dramatically under small methodological changes.

Report ranking stability where useful.

A model that produces completely different rankings under minor specification changes should not be presented as highly reliable.

---

# 49. MODEL PERFORMANCE VS BUSINESS VALUE

Do not assume that the model with the lowest RMSE is automatically the most useful recruitment model.

Compare:

- statistical accuracy
- ranking quality
- calibration
- breakout identification
- simulated value creation
- stability
- interpretability
- data requirements

Explain the tradeoffs.

A slightly less accurate model may be preferred if it is substantially more interpretable or robust.

---

# 50. HIRING-MANAGER PERSPECTIVE

The finished project should demonstrate:

## Data Science

- supervised learning
- regression
- classification
- feature engineering
- validation
- uncertainty
- explainability

## Data Engineering

- ingestion
- cleaning
- entity resolution
- reproducibility
- data quality
- lineage

## Soccer

- positional context
- team effects
- player development
- transfer markets
- MLS roster economics

## Business

- opportunity cost
- risk
- uncertainty
- acquisition vs resale value
- decision-making

A hiring manager should be able to think:

**"This person understands how analytics actually gets used by a sporting organization."**

The project should NOT look like:

"Downloaded a soccer dataset → trained XGBoost → showed feature importance."

It should look like:

"Identified a real sporting problem → assembled messy multi-source data → created reliable entities → constructed leakage-free historical observations → developed defensible targets → compared models → performed temporal backtesting → quantified uncertainty → translated results into recruitment decisions."

---

# 51. MOCK PROFESSIONAL REVIEW

Before declaring the project complete, conduct a formal mock review.

Review the project as:

## MLS Sporting Director

Ask:

- Would I actually use this to identify players for further scouting?
- Is the Opportunity Score understandable?
- Are the recommendations actionable?
- Does the model recognize recruitment risk?

## MLS Data Scientist

Ask:

- Is the methodology statistically defensible?
- Is temporal validation correct?
- Is leakage controlled?
- Are uncertainty estimates credible?
- Are conclusions robust?

## Data Engineer

Ask:

- Can another person reproduce this?
- Is the pipeline modular?
- Is data lineage clear?
- Are failures detectable?
- Are tests meaningful?

## Professional Scout

Ask:

- Does the analysis understand soccer context?
- Are recommendations interpretable?
- Does it identify useful scouting questions?
- Does it acknowledge what the data cannot see?

## Quantitative Sports Economist

Ask:

- Are market value, salary, transfer fee, and acquisition cost properly distinguished?
- Is selection bias addressed?
- Is the economic interpretation defensible?
- Is the undervaluation concept actually tested?

## Hiring Manager

Ask:

- Does this demonstrate technical sophistication?
- Does this demonstrate business judgment?
- Does this show awareness of limitations?
- Is the project differentiated from a typical ML portfolio project?
- Could the candidate explain every major design decision?

If any reviewer identifies a major weakness:

**DO NOT declare the project complete.**

Fix the weakness and repeat the review.

Create:

FINAL_REVIEW.md

---

# 52. FINAL QUALITY BAR

Before completion, verify all of the following.

## Data

- [ ] Sources documented
- [ ] Licensing considered
- [ ] Historical coverage documented
- [ ] Missingness analyzed
- [ ] Entity resolution validated
- [ ] Data quality checks automated

## Modeling

- [ ] Baselines implemented
- [ ] Multiple models compared
- [ ] Temporal validation used
- [ ] Leakage audit completed
- [ ] Multicollinearity investigated
- [ ] Financial circularity investigated
- [ ] Position effects evaluated
- [ ] Uncertainty evaluated
- [ ] Model stability evaluated

## Business

- [ ] Backtest implemented
- [ ] Baselines compared
- [ ] Opportunity Score documented
- [ ] Potential undervaluation separately investigated
- [ ] Salary economics analyzed
- [ ] Selection bias discussed
- [ ] Scouting framework implemented

## Engineering

- [ ] Modular Python code
- [ ] Reproducible pipeline
- [ ] Configuration
- [ ] Tests
- [ ] Data lineage
- [ ] Documentation

## Product

- [ ] Dashboard
- [ ] Player profile
- [ ] Opportunity board
- [ ] Comparable players
- [ ] Explainability
- [ ] Methodology page

## Communication

- [ ] README
- [ ] Data sources
- [ ] Methodology
- [ ] Model card
- [ ] Scouting framework
- [ ] Leakage audit
- [ ] Final review
- [ ] Executive summary

---

# 53. FINAL EXECUTIVE SUMMARY

Create:

EXECUTIVE_SUMMARY.md

It should summarize:

1. Business problem
2. Data assembled
3. Historical coverage
4. Methodology
5. Best-performing model
6. Temporal validation results
7. Key findings
8. Potential undervaluation findings
9. Salary findings
10. Backtest results
11. Example player recommendations
12. Uncertainty
13. Limitations
14. Practical scouting application
15. What should be investigated next

Do not fabricate results.

Only populate empirical findings after the actual pipeline has been executed.

---

# 54. REQUIRED FINAL NARRATIVE

The final project should honestly support a narrative similar to:

"We assembled historical MLS player, performance, salary, market-value, and transfer data; constructed a leakage-free player-season dataset; modeled future player-value appreciation; validated predictions using rolling historical backtests; evaluated the incremental value of salary and market information; investigated potential undervaluation signals; quantified uncertainty; and created an interpretable Opportunity Score to identify MLS players who historically would have represented attractive opportunities for further recruitment investigation."

Do not claim more than the data supports.

---

# 55. MOST IMPORTANT PRINCIPLE

The objective is NOT:

"Build the best machine-learning model."

The objective is:

**Build the most credible, reproducible, statistically defensible, soccer-aware decision-support system possible with the available data.**

Correctness > sophistication.

Reproducibility > convenience.

Transparency > black-box complexity.

High-quality data > large amounts of poor data.

Temporal validation > random validation.

Defensible assumptions > impressive-looking results.

Modular code > giant notebooks.

Useful scouting insights > generic ML metrics.

Honest limitations > overclaiming.

---

# 56. STARTING INSTRUCTION

BEGIN WITH PHASE 1 ONLY.

Do NOT write the model.

Do NOT build the dashboard.

Do NOT fabricate sample data.

Do NOT assume data availability.

First:

1. Inspect the repository.
2. Inspect all available files.
3. Determine the current structure.
4. Research realistic data sources.
5. Assess licensing/access.
6. Assess historical coverage.
7. Assess data quality.
8. Identify entity-resolution challenges.
9. Identify leakage risks.
10. Identify multicollinearity and financial-circularity risks.
11. Identify selection/survivorship bias.
12. Propose the architecture.
13. Create DISCOVERY.md.
14. Create the initial DATA_SOURCES.md.
15. Provide the Phase 1 review.

Then STOP.

Wait for approval before proceeding to Phase 2.

At every subsequent phase:

**BUILD → TEST → AUDIT → REVIEW → STOP**

Only proceed when the phase passes its acceptance criteria.
