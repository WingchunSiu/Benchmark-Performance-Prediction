# Development error review, 27 October 2026

Selection: 40 questions uniformly without replacement from the 793-row development set, NumPy seed 4671027. Layer-24 predictions fixed before inspection. Seven predictions disagree with a 0.5 decision threshold, all predicted successes with recorded failure labels. This small diagnostic is not an estimate of general predictor accuracy or label-error prevalence.

Raw questions and the sampled manifest remain in Modal at `/runs/cs467-midterm-audit-20261027-v1/audit.json`. The audit inspected seven original response tails and reference answers from the pinned GCM source. No labels were changed.

| Source row | Predicted success | Manual observation |
|---|---:|---|
| mmlu:3116 | 0.644 | Truth-table construction followed by an incorrect summary; misses a counterexample. |
| mmlu:6133 | 0.745 | Compound-interest calculation has incorrect numerical arithmetic and returns 372 rather than reference 382. |
| mmlu:5954 | 0.816 | Response's stated mixing rule conflicts with selected option; reference option itself has inconsistent volumes. |
| mmlu:10442 | 0.511 | Recorded failure despite explicitly identifying the reference option as true; likely grading mismatch. |
| mmlu:6864 | 0.532 | Context-sensitive procedural question with a fixed answer; contextual ambiguity, not independently adjudicated medically. |
| mmlu:8855 | 0.735 | Biological tradeoff discussion selects an option inconsistent with the reference's average-fitness explanation. |
| mmlu:1340 | 0.516 | Econometric relationship explained with wrong sign relative to reference; specialized knowledge uncertainty. |

Research actions: collect a documented fixed answering policy and explicit final-answer checker; include varied reasoning with repeated outcomes; compare linear versus nonlinear feature interactions. Individual failed outcomes can occur under a valid nonzero success probability, so threshold disagreements are not proof that those numerical probabilities are miscalibrated.

Reproduce: `modal run exploration/midterm_audit_20261027/run.py` and `modal run exploration/midterm_audit_20261027/run.py --stage errors` from the project directory. Only aggregate counts are written locally.
