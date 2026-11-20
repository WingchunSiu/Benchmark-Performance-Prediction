# Decision rules for the independent diagnostic

Recorded before inspecting new outcomes on November 7, 2026. Question membership,
heads, calibrators and predictions are fixed. The comparison concerns one output
instruction change, with identical question content and choices.

1. If the letter arm repeats a large overestimate, the preceding MMLU problem is
   not limited to its particular 200-question groups. Report the new group bias
   and uncertainty rather than pooling it into the old test after the fact.
2. Compare the paired forecast change with the paired observed-success change.
   A mismatch supports sensitivity of this fixed predictor to this instruction.
   A matching change can instead reflect the different answering policy. Neither
   result isolates every aspect of formatting or proves a training-coverage cause.
3. If neither shift is clear while the bias persists, this particular answer-form
   change is insufficient to explain the bias. Do not generalize that to all
   prompt choices, representations or nonlinear methods.
4. Check mapping/compliance and the letter-arm legacy checker before interpreting
   a policy effect. Use the all-unmapped-correct bound and bounded manual review.
   A source-reference concern is reported separately; primary references remain
   fixed. The bound covers recorded mapping failures only.

All eight frozen methods are reported. TF-IDF has identical predictions in both
arms by construction. No method is selected or refitted using this diagnostic.
The reserved 160 questions remain unused for future confirmation. A future
repair fitted on diagnostic labels needs separate confirmation questions.
