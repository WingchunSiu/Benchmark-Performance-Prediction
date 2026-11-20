# Course requirements audit — 1 November 2026

Source: [CSCI467 project requirements](https://usc-csci467.github.io/project), read in full.

## Key distinction

The midterm requires at least two methods, including a learned method and a baseline. It does not require the learned method to exceed a linear classifier. The current report includes logistic heads, surface/constant/verbal baselines, and a trained nonlinear MLP, so the methods requirement is covered.

The final requires a new method or substantive refinement beyond the midterm, beyond changing hyperparameters; its new method must be more advanced than a linear classifier. A frozen Qwen representation plus a trained logistic head is conventionally a linear probe. The backbone's nonlinearity should not be relied on to satisfy this requirement.

The existing MLP is genuinely nonlinear: 4096 inputs → 256 ReLU units → one output. Training implementation is in ../experiments/controlled_math/generalization/experiment.py, with trials and results in fit_extra.json. It is already in the midterm, so merely keeping it does not establish a new final-stage method.

## Consequence for the plan

Keep the original logistic as a strong reference. Coverage experiments, C/layer selection, or more samples alone do not safely satisfy the final-method requirement. A substantive, inexpensive nonlinear predictor/refinement still needs to be designed and tested for the final. Do not choose an architecture merely for complexity; tie its mechanism to a demonstrated prediction limitation.

The FAQ explicitly permits new methods that fail to improve, provided the process, hyperparameter trials, and development-error analysis are thorough. The best-performing final system can therefore remain logistic while reporting a properly investigated nonlinear method.

No new method has been implemented or launched as part of this audit.

## Other final deliverables

- Five to six body pages, plus references, including an abstract.
- Comprehensive comparison with earlier methods and baselines.
- Another manual error analysis with the final model.
- A shared repository/cloud link containing code, created data or dataset-source links, and reproduction commands.
- The significant-change rule asks groups to consult course staff when making a significant project change; this audit does not determine whether the existing method pivot meets that threshold.
