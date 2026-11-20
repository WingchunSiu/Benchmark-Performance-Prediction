# Related findings checked on 26 October 2026

These are primary-source observations and hypotheses, not independent validation of our Qwen3-8B experiment. A probe is a small model trained on frozen representations to predict a label. A norm measures vector magnitude.

## Closest task: predicting code correctness before generation

[Di Cicco, 2026, version 3](https://arxiv.org/html/2606.14530v3), a preprint, uses Qwen3-4B-Instruct-2507 on 444 LiveCodeBench tasks. Sections 3.1–3.2 select layers inside training folds. The layer-29–36 landscape is nearly flat, with layer 30 slightly ahead of 36. The reported layers are statistically close. This is a direct precedent for pre-answer probing and an earlier-layer preference, but not strong evidence for a universal optimal layer. The paper also tests prompt length as an alternative explanation.

## Text representations, with a useful vision counterexample

[Skean et al., Layer by Layer, 2025](https://arxiv.org/html/2502.02013v2), Sections 4.1 and 6, compares layers on 32 text-embedding tasks and finds intermediate layers often useful. In its vision experiments, autoregressive AIM also peaks before the final layer; most other tested vision models improve toward the end. Training objective matters. Correlations involving their representation metrics do not establish the mechanism behind our probability-prediction result.

## Protein models: objective alignment matters

[Joeres et al., 2026, version 4](https://arxiv.org/html/2608.12090v4), a preprint, studies 13 protein models and 15 downstream tasks. Whole-protein prediction often favors intermediate layers; residue-level tasks tend to improve with depth. End-to-end fine-tuning toward whole-protein tasks shifts later representations toward those tasks. This supports studying the mismatch between local pretraining targets and whole-input evaluation targets. It does not identify a particular Qwen layer or test our normalization control.

## Earlier vision evidence for specialization

[Yosinski et al., 2014](https://arxiv.org/abs/1411.1792) finds that higher-layer specialization and co-adaptation can hinder feature transfer in convolutional networks. This supplies a general reason to question final-layer universality, rather than proving that layer 24 must contain more information than layer 36.

## Magnitude can carry useful information, but context matters

[MagFace, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Meng_MagFace_A_Universal_Representation_for_Face_Recognition_and_Quality_Assessment_CVPR_2021_paper.html) explicitly trains face embeddings so their pre-normalization magnitude tracks recognizability. Its magnitude signal is encouraged by its learning objective; it cannot be assumed to arise identically in a frozen language model.

[The Tell-Tale Norm, ICML 2026](https://proceedings.mlr.press/v306/zhang26ae.html) studies hidden-state magnitude in relation to reasoning activity and proposes norm-guided inference methods. The abstract and publication page were checked, not the full method or code. Reasoning activity is a different target from a question's eventual correctness, so this is a lead rather than an explanation of our result.

## Research implication

Neither “use a hidden-state predictor” nor “try intermediate layers” is novel by itself. The useful project contribution would be a reliable predictor for a fixed answering model on new task families, plus controlled evidence about what affects its accuracy. The present 2x2 control separates layer choice from removal of vector magnitude; it does not prove that the remaining difference is caused by next-token specialization.
