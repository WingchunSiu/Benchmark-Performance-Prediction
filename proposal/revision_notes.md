# Proposal revision — October 4, 2026

Title: Predicting LLM Success Before Generation through Decision Model Adaptation.

The proposal is organized around the research question, not a Tev replication or a particular existing rollout dataset. The primary plan is to construct outcome data from a fixed open solver on public math problems. An approximately 2–4B instruction-tuned model is a starting point, with Qwen3.5-4B as an example rather than a required checkpoint. GSM8K is the initial benchmark; a training/development pilot determines whether a harder MATH subset is needed.

Planning target: about 4,000 train / 500 validation / 1,000 test problems. Begin with one outcome per problem; up to five validation/test outcomes per problem if budget permits. This is 5,500 initial generations, or 11,500 with five samples on every validation/test problem, excluding pilot calls. Actual token cost depends on the selected policy and pilot throughput. No new rollouts or training were launched during this revision.

Core methods: constant-rate and TF-IDF baselines; linear and MLP probes on frozen input activations; a matched prediction head with LoRA backbone adaptation. The predictor starts from the solver checkpoint, but predicts the unchanged solver's outcomes. General decision training, a second model, and reasoning-budget control are optional extensions.

Course mapping: introduction defines input/output and motivation; related work covers capability prediction, decision adaptation and calibration; dataset section gives collection, splits, grading, metrics and efficiency; methods specify algorithms and challenges. Midterm includes baselines, frozen probes, dev hyperparameter comparisons, and manual error analysis yielding at least two improvements. Final adds backbone adaptation beyond tuning and repeats error analysis. Reproducible data manifests and run commands are deliverables.

Public data research: CoffeeGitta/difficulty-gsm8k-generations contains Qwen2.5-Math-1.5B-Instruct outcomes (5,979/1,494/1,319 split sizes). CoffeeGitta/difficulty-MATH-generations also contains that configuration (6,000 train problems; inspected record has five samples, temperature .7, max length 3,000). These are alternatives if the chosen solver matches, not a reason to dictate the model. No matching repeated-outcome corpus for Tev's exact parent was verified in this search. Tev's model card confirms it retains the language-model head; its generic classification data are not solver success labels.

Sources:
- https://usc-csci467.github.io/project
- https://github.com/togethercomputer/tev1
- https://huggingface.co/togethercomputer/Tev1-4B-experimental
- https://github.com/KabakaWilliam/llms_know_difficulty
- https://huggingface.co/datasets/CoffeeGitta/difficulty-gsm8k-generations
- https://huggingface.co/datasets/CoffeeGitta/difficulty-MATH-generations
- https://arxiv.org/abs/2110.14168
- https://arxiv.org/abs/2103.03874

Earlier versions are archived locally. Author name remains a placeholder. Overleaf has not been synchronized. The built-in editor cannot compile the course's external style file; local Tectonic is used with the original course template. Final PDF has two body pages and one reference page.
