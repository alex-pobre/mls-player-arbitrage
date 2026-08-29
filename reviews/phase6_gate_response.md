Phase 6 approved. The negative result is the most valuable thing this project has produced: comp_residual clearing a pre-registered bar with the sign pointing the wrong way — overpaid players appreciating — and an increment-only table having shown that as success. Catching it twice over (direction-agnostic metric, then two-thirds explained by age) is the finding.

Lead with it. EXECUTIVE_SUMMARY should state the §31 answer as the triangulation, not as any single test: nested test finds signal, backtest cannot distinguish from picking cheapest, age controls remove two-thirds of the residual increment. Do not let "+0.220 R² over price, 5/5 folds" appear anywhere without the other two beside it.

§7.1 — the coverage asymmetry needs to sit next to that sentence. 99% vs 63% outcome coverage means the portfolios aren't measured on comparable populations, and §10.3 established missingness correlates with exit — so the cheapest portfolio's missing 37% is plausibly non-random in a direction that matters, and you cannot say whether the overlapping interval understates or overstates the gap. State that uncertainty explicitly rather than leaving "intervals overlap" to carry it.

§17.5 — keep the verdict, but promote the split. 0.96 stability to input noise against 0.38 to weighting is a finding, not a caveat: the score is robust to the data and fragile to analyst choices. §30 requires interpretability. Put that in DECISION_FRAMEWORK.md and the dashboard methodology page where a user of the score sees it, not only in the robustness section. If weighting sensitivity is that high, show how the top-N changes under the alternative weightings rather than only reporting the coefficient.

The numpy.float64 variant with no string in it — a float subclass that never reaches a default= hook, with NaN writing as a bare token — is a good catch and a genuinely different failure than the one I asked about. Confirm DQ-022 covers bare NaN/Infinity tokens in generated JSON, since those parse in JavaScript contexts and would reach the dashboard silently.

Proceed to Phase 7. Stop at that gate.

One framing note for Phase 7: the honest headline of this project is not that it found undervalued players. It is that it built an apparatus capable of determining that the signal is weak, direction-ambiguous, and largely explained by age — and reported that. Write the README and EXECUTIVE_SUMMARY so a reader understands that as the result, not as a disappointing footnote to a modelling exercise.
