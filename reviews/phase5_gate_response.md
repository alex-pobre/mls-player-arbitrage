Phase 5 approved. The json.dumps(default=str) bug is the most serious thing surfaced in this project — np.False_ becoming truthy "False", a failed check rendered as passed, no exception, plausible document, inverted conclusion. Fixing 15 call sites isn't enough: add a test that catches the class (assert no numpy scalar reaches a serialiser via default=str), and add a data-quality check that fails loudly if any check-result field is a string where a boolean is expected. This is the one failure mode that survives every other safeguard in the project because it produces no error.

Rebuilding the baseline after it scored −0.40 by carrying salary forward was the right call. A straw-man baseline would have invalidated the headline result.

§7.3 — you're right to want it challenged, and your own read is correct. Track 1's R² = 0.715 is close to uninformative given 94% one feature family on a mechanically persistent target. The headline is the margin over the naive baseline, not the level. Make this explicit everywhere the number appears — EXECUTIVE_SUMMARY, MODEL_CARD, README — in the same non-softening treatment the Track 2 framing gets.

Pre-register the consequence as a Phase 6 acceptance criterion, before running it: if the Track 1 residual does not carry out-of-sample signal, Track 1 is reported as a control, not a product. Write that into METHODOLOGY §15 now, with the test specified, so the verdict can't be negotiated after seeing the result. Note the converging evidence it has to overcome: the 0.087 R² salary ceiling, target stickiness, and 83 linear features losing to one variable.

Classifier calibration constrains §30. AUC 0.775 with Brier skill +0.041 means usable ordering and unusable probabilities. The Opportunity Score cannot multiply P(breakout) by projected value and call the result expected surplus — that requires calibrated probabilities you don't have. Either calibrate and re-verify, or build the score on rank/decile ordering and state plainly that it is an ordering, not an expectation. Label every component observed/estimated/predicted/simulated/assumed per §30 regardless.

Interval width is a finding, report it as one. A 90% interval spanning a factor of 4.6 — $235k–$1.1m on a $500k player — is calibrated and nearly unusable for a recruitment decision. Say so in the scouting layer rather than displaying intervals that imply more precision than they carry.

§5.4 — accepted, with the composition finding carried forward. Agreed the confound is smaller than Phase 4 implied since thin seasons are training-only. But the compensation SMD flipping +0.379 → −0.055 means coverage changed character, not just size, and size-matching can't fix it. Carry that as a hard precondition on any Phase 6 era comparison, as you have in §10 condition 1.

Proceed to Phase 6. Stop at that gate.
