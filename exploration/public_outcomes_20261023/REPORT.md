# Public-outcome Qwen3 pre-generation forecasting

Inputs: original question/prompt only. Targets: published Qwen3 historical acceptance. Joint MMLU + TriviaQA training; preserved source splits after duplicate quarantine. No new solver generations.

| Dataset | Predictor | NLL | Brier | AUROC | Accuracy @ .5 |
|---|---|---:|---:|---:|---:|
| all | frozen | 0.48369 | 0.15872 | 0.8133 | 76.827% |
| all | lora | 0.49011 | 0.16022 | 0.8154 | 76.782% |
| all | constant | 0.62680 | 0.21756 | 0.5000 | 68.011% |
| all | tfidf | 0.55640 | 0.18769 | 0.7226 | 71.478% |
| all | domain_prior | 0.61470 | 0.21232 | 0.5832 | 68.011% |
| all | subject_prior | 0.58218 | 0.19949 | 0.6765 | 68.445% |
| all | frozen_calibrated | 0.48349 | 0.15892 | 0.8133 | 76.498% |
| all | lora_calibrated | 0.48155 | 0.15858 | 0.8150 | 76.378% |
| all | constant_calibrated | 0.61572 | 0.21268 | 0.5832 | 68.011% |
| all | tfidf_calibrated | 0.55773 | 0.18828 | 0.7206 | 71.239% |
| all | domain_prior_calibrated | 0.61572 | 0.21268 | 0.5832 | 68.011% |
| all | subject_prior_calibrated | 0.58528 | 0.20096 | 0.6737 | 68.011% |
| mmlu | frozen | 0.47875 | 0.15751 | 0.7681 | 76.544% |
| mmlu | lora | 0.47661 | 0.15671 | 0.7788 | 76.718% |
| mmlu | constant | 0.57307 | 0.19194 | 0.5000 | 75.036% |
| mmlu | tfidf | 0.50945 | 0.16722 | 0.7077 | 75.964% |
| mmlu | domain_prior | 0.56194 | 0.18732 | 0.5000 | 75.036% |
| mmlu | subject_prior | 0.50605 | 0.16581 | 0.7138 | 75.935% |
| mmlu | frozen_calibrated | 0.47908 | 0.15792 | 0.7681 | 76.022% |
| mmlu | lora_calibrated | 0.47098 | 0.15548 | 0.7788 | 76.138% |
| mmlu | constant_calibrated | 0.56395 | 0.18804 | 0.5000 | 75.036% |
| mmlu | tfidf_calibrated | 0.51175 | 0.16827 | 0.7077 | 75.587% |
| mmlu | domain_prior_calibrated | 0.56395 | 0.18804 | 0.5000 | 75.036% |
| mmlu | subject_prior_calibrated | 0.51050 | 0.16792 | 0.7138 | 75.036% |
| triviaqa | frozen | 0.48894 | 0.16000 | 0.8361 | 77.127% |
| triviaqa | lora | 0.50446 | 0.16396 | 0.8322 | 76.850% |
| triviaqa | constant | 0.68392 | 0.24481 | 0.5000 | 60.543% |
| triviaqa | tfidf | 0.60632 | 0.20946 | 0.7027 | 66.708% |
| triviaqa | domain_prior | 0.67079 | 0.23891 | 0.5000 | 60.543% |
| triviaqa | subject_prior | 0.66312 | 0.23529 | 0.5703 | 60.481% |
| triviaqa | frozen_calibrated | 0.48818 | 0.15999 | 0.8361 | 77.004% |
| triviaqa | lora_calibrated | 0.49279 | 0.16187 | 0.8322 | 76.634% |
| triviaqa | constant_calibrated | 0.67076 | 0.23889 | 0.5000 | 60.543% |
| triviaqa | tfidf_calibrated | 0.60662 | 0.20955 | 0.7027 | 66.615% |
| triviaqa | domain_prior_calibrated | 0.67076 | 0.23889 | 0.5000 | 60.543% |
| triviaqa | subject_prior_calibrated | 0.66479 | 0.23608 | 0.5703 | 60.543% |

Raw NLL is primary; calibrated predictions are validation-only secondary analyses. All checkpoint choices use validation NLL. Paired intervals hold fitted models fixed. Public label and generation provenance limit interpretation; these are not fresh 16k-thinking rollouts.

Model weights, adapters, optimizer states, feature arrays and corpus remain on Modal volumes.
