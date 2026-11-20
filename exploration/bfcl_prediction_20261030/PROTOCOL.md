# BFCL initial-state prediction experiment

30 October 2026. Uses the public archive fixed in MULTITURN_POLICY.md. No new solver rollouts.

## Fixed comparisons

Primary data: 200 base and 200 long-context Qwen3-8B prompt-interface conversations. Additional missing-function/parameter variants are transfer diagnostics. Keep all variants of an underlying scenario together; merge exact initial-prompt duplicates across scenarios before random 60/20/20 splitting (seed 20261030). Train only on primary training records, choose regularization on primary development records, report held-out tests.

Compare frozen math-trained mixed layer-24, full layer-24 and full final-layer heads; the old training-rate constant; a new BFCL training-rate constant; BFCL-trained linear heads at layers 24 and 36; TF-IDF text features; and initial-prompt length features. Layer 24 is raw decoder output; layer 36 is the normalized final output. Select C using equal-category development NLL, with grids recorded in experiment.py. Clip every scored probability to [.005,.995].

## Initial information

Use only archived system instructions/tool definitions and the first user request. The public traces use thinking mode. Render with the released pinned Qwen3-8B thinking-mode template and confirm it matches BFCL's first-query serialization. Compare token counts to the archive where available. The archive names Qwen3-8B but does not pin a weight revision; feature extraction uses our existing fixed released revision. No assistant response, future user turn, tool result, hidden simulator state or reference solution enters features.

The first audit found 195/200 base/long-context pairs have the same first user request; system/tool definitions are identical in all 163 pairs with both recorded queries. Five pairs explicitly change the first request. For 37 context-limit failures the archive dropped inference logs; recover their initial request from the paired base query only after verifying canonical first user request, tool-domain set and excluded-tool set agree. These 37 do not include the five modified first requests. Record reconstruction provenance per row.

## Outcome and behavior analysis

Primary outcome is the official whole-conversation success label. Score files list failures only; success is the complement within a complete 200-ID result file, checked against the score header. Context-limit failures are part of the executed policy's outcome. Separately report the subset without context-limit errors, clearly identified as an outcome-conditioned sensitivity view.

Freeze predictions before test scoring. Report success-rate forecast errors, NLL, Brier, AUROC, probability groups, and paired group-bootstrap intervals. Analyze source, tool domain, reference-required steps, user turns and observed action count. Observed action count is a diagnostic outcome, since early failures can shorten execution.

Key initial-information diagnostic: compare paired tasks with identical initial prompts but different subsequent tool environments/outcomes. Quantify how often outcomes differ and their aggregate success-rate difference. A recorded single success/failure is a sample, so paired disagreements describe outcome variability, not independently known true per-task probabilities.

No test-based changes to the predictor in this round. Use the resulting error pattern to recommend the next training/input change.

Raw archives, task records, predictions and weights live on Modal at `/runs/cs467-bfcl-prediction-20261030-v1`. Local outputs are code and aggregate reports. GPU extraction only; head fitting runs on Modal CPU.
