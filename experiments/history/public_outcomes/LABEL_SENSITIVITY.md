# Final-option label sensitivity

Parsable MMLU test coverage: 561/3449. Label disagreements: 26.

| Predictor | Published NLL on this slice | Independent option NLL | Independent option AUROC |
|---|---:|---:|---:|
| frozen | 0.44285 | 0.40814 | 0.7814 |
| lora | 0.44041 | 0.40803 | 0.7856 |
| constant | 0.54847 | 0.52393 | 0.5000 |
| tfidf | 0.47989 | 0.44237 | 0.6916 |
| domain_prior | 0.52632 | 0.49079 | 0.5000 |
| subject_prior | 0.49245 | 0.45692 | 0.6493 |
| frozen_calibrated | 0.44573 | 0.40867 | 0.7814 |
| lora_calibrated | 0.43704 | 0.40625 | 0.7856 |
| constant_calibrated | 0.52377 | 0.48369 | 0.5000 |
| tfidf_calibrated | 0.48189 | 0.44062 | 0.6916 |
| domain_prior_calibrated | 0.52377 | 0.48369 | 0.5000 |
| subject_prior_calibrated | 0.49491 | 0.45363 | 0.6493 |

Supplemental parsable-final-option MMLU test slice only; selection depends on output form. Not a full-population error-rate estimate. No retraining or model selection using these test labels.
