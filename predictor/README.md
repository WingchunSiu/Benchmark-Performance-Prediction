# Fixed 8B success predictor

This folder makes the midterm baseline reusable. It uses the existing audited data.
The solver stays fixed. The model predicts success before answer generation.
See [RESULTS.md](RESULTS.md) for the completed verification and comparison.

- Solver: Qwen3-8B, revision `b968826d9c46dd6066d109eabc6255188de91218`.
- Training: 2,396 questions, with two sampled answers per question.
- Composition: 796 GSM8K, 800 easy MATH, and 800 harder MATH questions.
- Features: 4,096 values from the final normalized layer at the last prompt position.
- Head: training-only standardization and L2 logistic regression, with `C=0.001`.
- Scoring: probabilities bounded to `[0.005, 0.995]`; each test group has equal weight.

The 796-question mixed predictor is a separate training condition. It is not this baseline.
The Qwen3.5-9B experiment is also separate. Its labels and vectors are not used here.

## Export and verify

Run from this folder:

```sh
python3 -m unittest -v test_model.py
modal run remote.py
```

The remote command checks the original model hash and training membership.
It refits the head on CPU, checks its predictions, and exports a portable model.
It then reproduces the first-test and nine-group scores from saved data.

Model arrays, questions, labels, and prediction arrays stay on Modal.
Only aggregate verification results return to this folder.
The remote output is `/runs/cs467-final-layer-baseline-20261031-v1`.

## Compare one change

The runner supports two separate comparisons. Each changes one factor.
The first changes the head's weight penalty.
For example, use a stronger penalty:

```sh
modal run remote.py --candidate-c 0.0001
```

Training membership, features, labels, and scoring stay fixed.
Predictions are saved before scoring the candidate.
The original development score chooses between the baseline and candidate.
This keeps the original development bound of `[1e-7, 1-1e-7]`.
Test scoring keeps the reported bound of `[0.005, 0.995]`.
The command also reports the historical test scores as a regression check.
These tests have already been studied. They are not new independent evidence.

The second fits one blend weight for two existing, frozen predictors:

```sh
modal run remote.py --blend
```

It combines the full-data final-layer head and the 796-question mixed layer-24 head.
The development set selects the mixed-head weight from 0 to 1 in steps of 0.01.
The baseline is included at weight zero. No new solver labels are collected.
The command exports both heads and `blend.json` on Modal.
Use `blend_predictions(final_probabilities, mixed_probabilities, weight)` for inference.
Pass raw head probabilities and apply the scoring bound after blending.
Weight-penalty and blend changes cannot be combined in one run.

The current development set contains mathematics only.
Adding science development data is a separate data-collection experiment.
No existing test questions are moved into development.

## Use the exported model

Run this on the remote volume, with cached final-layer vectors:

```python
from model import SuccessPredictor

head = SuccessPredictor.load('/runs/cs467-final-layer-baseline-20261031-v1/baseline.npz')
probabilities = head.predict(final_layer_vectors)
```

The input must come from the pinned solver and the matching prompt policy.
This module does not load the solver or generate answers.
