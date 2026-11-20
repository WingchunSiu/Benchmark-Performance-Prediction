# Improving one-model success prediction

Date: 24 October 2026 (America/Los_Angeles). All experiments are complete. The answering model is Qwen3-8B. The predictor estimates whether that fixed model will answer a question correctly.

## Main result

Broader training coverage improved prediction on subjects excluded from predictor training. At a fixed budget of 1,000 labeled questions, covering 41 subjects instead of 12 reduced average prediction loss from 0.505 to 0.489. Using all 6,741 training questions reduced it to 0.478. No answer labels from the final ten test subjects were used to train, select, or calibrate these predictors.
The neural correction did not improve the result. Reweighting subjects gave a small numerical gain, but its uncertainty interval includes no gain. The strongest supported improvement is training coverage and additional relevant examples, not a larger prediction head.

## Terms

- **Answering model:** Qwen3-8B, whose historical answers supply correct/incorrect labels.
- **Question vector:** the frozen 8B model’s internal vector after reading a question. The input contains no answer or correctness label.
- **Prediction head:** a small trained function that maps the question vector to a probability of correctness. The basic head is logistic regression: a weighted sum followed by a function that converts it to a probability.
- **Loss (NLL):** a score for probability errors. Lower is better. A decrease of 0.01 is not a one-percentage-point increase in the answering model’s accuracy.
- **Unseen-subject test:** subjects with no labels used in predictor fitting or model selection. This is stronger than withholding only individual questions.
- **Within-subject test:** new questions from subjects included in training. This description applies to the broad models; for a narrow model, some subjects in this reference test are absent from its 12-subject subset.
- **Equal-subject average:** compute loss separately for each subject, then average those numbers. A large subject does not dominate the score.
- **AUROC:** how well probabilities rank correct answers above incorrect answers; 0.5 is random ranking. It does not establish probability accuracy.

## Experiment design

We used cached vectors and published historical labels. The 8B model was not fine-tuned. Entire subjects were separated into three groups before training:

- 41 training subjects: 6,741 original training questions. The original validation questions give a within-subject validation reference.
- Six development subjects: 793 questions used only for choosing regularization, neural checkpoints, and candidate methods. These subjects were not used for gradient updates.
- Ten final test subjects: 3,090 questions, including 411 math questions. Their labels were not used for any design iteration in this study.
- An additional reference test contains 2,439 new questions from the 41 available training subjects.
The math test subjects are abstract algebra, college mathematics, and high-school statistics. Other final test subjects are college physics, electrical engineering, computer security, professional law, professional medicine, high-school world history, and philosophy. The development subjects include high-school mathematics; elementary mathematics remains available for training. Thus this tests transfer to new math subjects, not learning math prediction with no math experience at all.
All preprocessing was fitted only on training rows. Three fixed sampling seeds selected 12-subject subsets and the matched 41-subject samples. Each condition uses exactly 1,000 examples. Capped equal-per-subject sampling makes the limited training budget cover its chosen subjects. The full-data model uses all available 6,741 examples.

## Results on final test subjects

All numbers below are equal-subject average NLL. The 1,000-example rows average losses from three separately trained predictors; they are not ensembles.

| Training setup | Training examples | Ten unseen subjects | Three unseen math subjects |
|---|---:|---:|---:|
| 12 subjects | 1,000 | 0.50459 | 0.44388 |
| 41 subjects | 1,000 | 0.48949 | 0.43893 |
| 41 subjects, all available questions | 6,741 | 0.47755 | 0.41500 |
| Same data, equal-subject training weights | 6,741 | 0.47388 | 0.41586 |
| Same data, neural correction | 6,741 | 0.47787 | 0.41479 |
| Add TriviaQA training questions | 15,983 | 0.47821 | 0.42077 |

The equal-subject weighted model was selected before test evaluation because it had the lowest development loss. Its final test loss was 0.47388 versus 0.47755 for the ordinary full-data model. We do not claim a reliable improvement from weighting. The half-weighting variant scored 0.47257 on the test, but it was not the selected candidate; we do not replace the selection with that test winner.

## What the uncertainty estimates support

Negative differences mean the changed method is better. Fixed-subject intervals resample questions within each subject. Subject-resampling intervals show variation across the evaluated subjects. Both keep the fitted models fixed; neither represents all uncertainty from collecting new training data.

| Change | Difference in average loss | 95% interval, fixed subjects | 95% interval, subject resampling |
|---|---:|---|---|
| Broader coverage, same 1,000 examples | -0.01510 | [-0.02450, -0.00539] | [-0.03271, -0.00049] |
| Use all 6,741 examples instead of broad 1,000 | -0.01194 | [-0.02301, -0.00078] | [-0.02300, -0.00069] |
| Equal-subject weighting versus ordinary full data | -0.00367 | [-0.01425, 0.00624] | [-0.01674, 0.00890] |
| Neural correction versus ordinary full data | 0.00032 | [0.00006, 0.00057] | [-0.00013, 0.00072] |
| Add TriviaQA versus ordinary full data | 0.00065 | [-0.01097, 0.01183] | [-0.01255, 0.01412] |

The coverage change improved loss in all three fixed sampling runs: −0.00205, −0.01655, and −0.02671. The first run alone is inconclusive. The table’s coverage interval applies to their mean loss difference, conditional on these three trained pairs; it is not an estimate over every possible choice of training subjects.
On the 411 math questions, using all relevant training examples rather than the broad 1,000-example sample reduced loss by 0.02393; the fixed-subject 95% interval is [−0.04534, −0.00116]. These are multiple-choice math questions. This does not yet establish performance on long, free-response mathematical reasoning.

## Absolute quality, not just improvement

The ordinary full-data predictor gives:

| Evaluation | Questions | Predictor loss | Fixed training success-rate loss | AUROC |
|---|---:|---:|---:|---:|
| New questions, familiar subjects | 2,439 | 0.45929 | 0.53277 | 0.7651 |
| Unseen subjects | 3,090 | 0.47755 | 0.52571 | 0.7194 |
| Unseen math subjects | 411 | 0.41500 | 0.45084 | 0.6959 |

The fixed-rate reference predicts the same probability for every question, using only the answering model’s training success rate. The predictor gives useful information beyond that constant. For math, the loss improvement over the constant is numerically positive, but the fixed-subject confidence interval narrowly includes zero; the stronger supported math result is improvement over the smaller trained predictors.
For the ordinary full-data model, mean probability on familiar-subject test questions is 77.7%, versus 77.5% actual correctness. On the unseen-subject questions, mean probability is 60.9%, versus 64.2% actual correctness. These means weight questions, not subjects, and matching a mean alone would not prove good probabilities for individual questions.

## Design iterations and what they taught us

1. **Coverage first:** three matched-budget comparisons supported broader subject coverage. This is evidence that limited training experience was a real restriction.
2. **More relevant data:** expanding to all MMLU training rows improved transfer further. Adding 9,242 TriviaQA training records did not reliably improve unseen-MMLU-subject loss. More data from any source is not automatically useful.
3. **More flexible readout:** a small neural correction was trained on one Modal L4 GPU. It started at exactly the linear baseline, and epoch zero was eligible for selection. Four of six runs selected epoch zero. The two three-seed ensembles gave negligible development gain and no useful final gain. This tested one small neural design; it does not prove that every nonlinear model will fail.
4. **Training weights:** giving small subjects more influence slightly improved development and final average loss. Evidence is not strong enough to recommend it as a proven gain.
5. **Selection rule:** selecting the linear head on familiar-subject validation versus unseen-subject development chose the same regularization value in this run. There was no gain from that change alone.

## What to keep

Keep the ordinary full-data linear predictor as the practical baseline. It uses broad relevant training data, has low inference overhead after the question vector is available, and has a supported improvement over the smaller training sets. Keep the preselected subject-weighted model as an experimental candidate, with its uncertainty reported. Do not present the neural correction as an improvement.
The next substantial extension should collect more relevant reasoning examples under one explicit generation and scoring policy, then test on a new reasoning family. The current evidence supports better training coverage as the leading direction. It does not support spending more compute on the current neural head.

## Scope and reproducibility

This is an exploratory study of historical data that earlier experiments already examined. The new predictors excluded the final subjects, and the present design was frozen before their evaluation, but this is not a newly collected independent benchmark. Published generation settings are incomplete, so the target is the published Qwen3-8B acceptance labels, not a fully reconstructed stochastic answering policy. No new-task 100-label adjustment was used here.
All raw questions, vectors, labels, and fitted models remain on Modal in `/runs/cs467-robust-success-20261024-v1`. Local files contain code and small aggregate reports only. No new answers were generated. One L4 GPU was used for the small neural heads; model fitting and analysis otherwise used CPUs. The neural function reported 6.43 seconds of measured work after imports, excluding image build, scheduling, and other billing overhead.
Key files:
- `protocol.json`: initial split and coverage experiment.
- `neural_protocol.json` and `balanced_protocol.json`: development-stage revisions.
- `candidate_lock.json` / `lock.json`: choice before final evaluation and hashes of frozen predictions.
- `fit.json`, `neural_development.json`, `balanced.json`: all development results.
- `evaluate.json`, `diagnostics.json`: final metrics and uncertainty estimates.
- `study.py`, `remote_run.py`, `neural_run.py`: reproducible implementation.
Checks included unique question groups, aligned cached vector IDs, training-only feature normalization, optimizer convergence, prediction hashes at evaluation, and direct checks of balanced sampling and equal-subject scoring.
