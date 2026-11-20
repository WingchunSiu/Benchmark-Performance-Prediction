"""Render scientific figures and a factual report from saved experiment outputs."""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
NAMES={"constant":"Train prior","surface":"Surface counts","tfidf":"TF-IDF","tfidf_human":"TF-IDF + metadata","math_linear":"Frozen math + linear","generic_linear":"Frozen generic + linear","frozen_mlp":"Frozen math + MLP","lora_selected":"LoRA + MLP"}


def main():
    test=json.loads((ROOT/"test_results.json").read_text());fit=json.loads((ROOT/"fit_results.json").read_text());lock=json.loads((ROOT/"LOCK.json").read_text());live=json.loads((ROOT/"live_benchmark_results.json").read_text());training=json.loads((ROOT/"student/training_metadata.json").read_text());calibration=json.loads((ROOT/"calibration_diagnostics.json").read_text())
    labels={s:json.loads((ROOT/f"labels_{s}.json").read_text())["rows"] for s in ["train","validation","test"]}
    figdir=ROOT/"figures";figdir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    names=list(NAMES);fig,ax=plt.subplots(figsize=(10,4.4));vals=[test["methods"][k]["brier"] for k in names]
    ax.barh(np.arange(len(names)),vals,color=["#b0b8c3"]*4+["#218c8d","#d99a39","#218c8d","#745bb1"]);ax.set_yticks(np.arange(len(names)),[NAMES[k] for k in names]);ax.invert_yaxis()
    for i,v in enumerate(vals):ax.text(v+.002,i,f"{v:.4f}",va="center",fontsize=9)
    ax.set_xlim(0,max(vals)*1.2);ax.set_xlabel("Rollout Brier score (lower is better)");ax.set_title("Question-only success approximation: 400 untouched test questions",fontweight="bold");fig.tight_layout();fig.savefig(figdir/"prediction_brier.png",dpi=180);plt.close(fig)
    selected=["constant/uniform",lock["chosen_cheap"],lock["chosen_neural"]];legend=["Uniform",f"Cheap: {lock['chosen_cheap']}",f"Neural: {lock['chosen_neural']}"]
    fig,ax=plt.subplots(figsize=(9,4.3))
    for key,label,color in zip(selected,legend,["#8795ab","#d99a39","#218c8d"]):
        u=test["replay"][key];ax.plot([.25,.5,.75],[u["useful_at_quarter_budget"],u["useful_at_half_budget"],u["useful_at_threequarter_budget"]],"o-",label=label,color=color)
    ax.set_xlabel("Fraction of full-pool output-token budget");ax.set_ylabel("Mixed groups collected (boundary interpolated)");ax.set_title("Held-out replay: prediction overhead charged",fontweight="bold");ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(figdir/"replay_utility.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9.4,4.5));colors=["#8795ab","#d99a39","#218c8d","#bac2cd"];keys=["uniform","cheap","neural"]
    aggregate_source=dict(live["aggregates"])
    if (ROOT/"posthoc_cost_control_results.json").exists():
        keys.append("cost_control");aggregate_source["cost_control"]=json.loads((ROOT/"posthoc_cost_control_results.json").read_text())["aggregates"]["cost_control"]
    for j,(key,color) in enumerate(zip(keys,colors)):
        aggregate=aggregate_source[key];values=aggregate["replica_groups_per_second"]
        ax.bar(j,aggregate["mixed_groups_per_second"],color=color,width=.6,hatch="//" if key=="cost_control" else None);ax.scatter(j+np.linspace(-.08,.08,len(values)),values,color="#25313b",s=25,zorder=3)
    labels_plot=["Uniform","Locked cheap policy","Locked neural policy"]+(["Length only*\n(post-hoc)"] if len(keys)==4 else [])
    ax.set_xticks(np.arange(len(keys)),labels_plot);ax.set_ylabel("Mixed groups / charged warm second");ax.set_title("Fresh generation benchmark: three sampler seeds",fontweight="bold");ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True);fig.tight_layout();fig.savefig(figdir/"live_throughput.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.8,4.2))
    for name in [k for k in training["candidates"] if k.startswith("lora_")]:
        h=training["candidates"][name]["history"];ax.plot([r["epoch"] for r in h],[r["validation_rate_mse"] for r in h],"o-",label=name)
    ax.axhline(min(v["best_validation_rate_mse"] for k,v in training["candidates"].items() if k.startswith("frozen_")),ls="--",color="#218c8d",label="Selected frozen MLP")
    ax.set_xlabel("Epoch");ax.set_ylabel("Validation rate MSE (selection equivalent to Brier)");ax.set_title("More adaptation did not guarantee better validation error");ax.legend(fontsize=9);fig.tight_layout();fig.savefig(figdir/"adaptation_curve.png",dpi=180);plt.close(fig)
    # Coverage is reported rather than assuming selected groups represent the pool.
    records={r["index"]:r for r in map(json.loads,(ROOT/"records.jsonl").read_text().splitlines())};coverage=[]
    for policy in selected:
        for replica in test["replay"][policy]["replicas"]:
            chosen=set(replica["completed_questions_at_0.5"])
            for subject in sorted({records[r["index"]]["type"] for r in labels["test"]}):
                rs=[r for r in labels["test"] if records[r["index"]]["type"]==subject];keep=[r for r in rs if r["index"] in chosen]
                coverage.append({"policy":policy,"replica":replica["group_replica"],"subject":subject,"pool_questions":len(rs),"selected_questions":len(keep),"retention":len(keep)/len(rs),"pool_mixed_groups":sum(r["mixed_groups"][replica["group_replica"]] for r in rs),"selected_mixed_groups":sum(r["mixed_groups"][replica["group_replica"]] for r in keep)})
    pd.DataFrame(coverage).to_csv(ROOT/"coverage.csv",index=False)
    generation_meta=[json.loads(f.read_text()) for f in (ROOT/"rollouts").glob("*.json")]
    fit_seconds=sum(m["generation_seconds"] for m in generation_meta if m["chunk_key"].startswith(("train_","validation_")))
    test_seconds=sum(m["generation_seconds"] for m in generation_meta if m["chunk_key"].startswith("test_"))
    direct=live["aggregates"];uniform_per=direct["uniform"]["total_charged_seconds"]/direct["uniform"]["total_mixed_groups"];neural_per=direct["neural"]["total_charged_seconds"]/direct["neural"]["total_mixed_groups"];saving=uniform_per-neural_per
    non_lora_bound=max(0.,training["seconds"]-sum(v["candidate_seconds_before_benchmark"] for k,v in training["candidates"].items() if k.startswith("lora_")))
    amortization={"uniform_seconds_per_mixed_group":uniform_per,"neural_seconds_per_mixed_group":neural_per,"saving_seconds_per_mixed_group":saving,"all_student_experiment_seconds":training["seconds"],"non_lora_work_upper_bound_seconds":non_lora_bound,"fresh_fit_label_generation_seconds":fit_seconds,"break_even_mixed_groups_student_work_only":training["seconds"]/saving if saving>0 else None,"break_even_mixed_groups_including_fresh_fit_labels":(training["seconds"]+fit_seconds)/saving if saving>0 else None,"break_even_frozen_work_upper_bound_with_reused_labels":non_lora_bound/saving if saving>0 and lock["chosen_neural"].startswith("frozen_mlp/") else None,"scope":"Conservative pilot-wide student work includes candidate search, features and benchmarking. Non-LoRA bound subtracts timed LoRA candidate work and still includes other search/bench overhead; not an exact selected-model training measurement. Excludes RPC/startup/billing overhead. Fresh labels can only be sunk if existing required rollouts are genuinely reusable under the same policy."}
    (ROOT/"amortization.json").write_text(json.dumps(amortization,indent=2))
    acquisition=[]
    for split,rs in labels.items():
        samples=[s for r in rs for s in r["samples"]]
        acquisition.append(f"| {split} | {len(rs)} | {len(samples)} | {np.mean([s['label'] for s in samples]):.2%} | {np.mean([g for r in rs for g in r['mixed_groups']]):.2%} | {sum(s['finish_reason']=='length' for s in samples)} |")
    method_table=[f"| {NAMES[k]} | {fit['validation_metrics'][k]['brier']:.4f} | {test['methods'][k]['brier']:.4f} | {test['methods'][k]['auroc_success']:.3f} |" for k in names]
    comparisons=[]
    for key,c in test["paired_brier"].items():comparisons.append(f"| {key} | {c['difference_a_minus_b']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] |")
    replay_table=[f"| {key} | {fit['validation_utility'][key]['useful_at_half_budget']:.2f} | {test['replay'][key]['useful_at_half_budget']:.2f} |" for key in selected]
    live_table=[]
    for key in ["uniform","cheap","neural"]:
        a=direct[key];reached=sum(r["target_reached"] for r in live["runs"] if r["policy"]==key)
        live_table.append(f"| {key} | {a['total_questions']} | {a['total_mixed_groups']} | {a['total_charged_seconds']:.2f} | {a['mixed_groups_per_second']:.3f} | {reached}/3 |")
    cmp=test["paired_brier"]["lora_selected_minus_frozen_mlp"]
    adaptation="LoRA improves test Brier over the matched frozen MLP in this run" if cmp["ci95"][1]<0 else "LoRA is worse than the matched frozen MLP in this run" if cmp["ci95"][0]>0 else "There is no clear test-Brier advantage for LoRA over the matched frozen MLP"
    neural_ratio=direct["neural"]["throughput_relative_uniform"];cheap_ratio=direct["cheap"]["throughput_relative_uniform"]
    count_fmt=lambda x:"not applicable" if x is None else f"{x:.0f}"
    lines=[
        "# Can a cheap student replace repeated success-rate estimation?",
        "",
        "2026-10-20. Controlled phase-2 pilot with actual student training and fresh solver generations. All test choices were locked before new test outcomes existed.",
        "",
        f"**Measured result:** the validation-selected neural screening policy achieved **{neural_ratio:.2f}×** the uniform policy's mixed-group throughput; the cheap policy achieved **{cheap_ratio:.2f}×**. {adaptation}. These are results for one fixed solver/workload, not evidence of self-awareness or a completed RL improvement.",
        "",
        "## What is being approximated, and why it could help",
        "",
        "The original solver performs full step-by-step reasoning. The student sees only the problem and predicts that solver's sampled-answer success probability. A four-answer group is useful for the screening proxy if it contains both correct and incorrect answers. Under independent fixed-policy samples, its probability is `m(p)=1-p^4-(1-p)^4`. This is the binary-reward group-relative-advantage setting used by [DAPO](https://dapo-sia.github.io/); it is not a general definition of all useful training data.",
        "",
        "The operational idea is to screen a pool cheaply, then spend full reasoning on promising groups. A successful result reduces the compute required to collect qualifying groups; it does not produce math answers without solving them, and it does not by itself establish better final RL accuracy. This is outcome supervision, not Glimmer's token-logit co-distillation.",
        "",
        "## Controlled setup",
        "",
        "Teacher: Qwen2.5-Math-1.5B-Instruct, revision `aafeb0fc6f22cbf0eaeed126eff8be45b0360a35`. Every new label uses the same vLLM0.8.5/torch2.6 bf16 runtime, source prompt, temperature0.7/top-p1/top-k−1, 3000-output-token cap, native context4096 and per-question seeds. Input length is bounded to512. Full versions/hashes are in the protocol and generation metadata.",
        "",
        "Questions preserve source train/validation/test boundaries; normalized duplicates are forbidden. The new 400-question test excludes all 800 previously inspected pilot questions. Reference answers stay in a separate local Math-Verify0.8/exact-arithmetic grader; they are never predictor input or teacher context. Percent/unit normalization follows the documented first-pilot grading policy. Truncated or missing-box answers count as failures, not dropped examples.",
        "",
        "| Split | Questions | New answers | Answer success | Mixed four-answer groups | Length-limited answers |",
        "|---|---:|---:|---:|---:|---:|",*acquisition,
        "",
        "The student target is a Monte Carlo success estimate: four training answers per question. Validation/test use eight, allowing two disjoint four-answer groups. Finite sampling remains noisy; rollout Brier evaluates individual outcomes without pretending these rates are exact ground truth.",
        "",
        "## Models and selection",
        "",
        "Frozen mathematical features use layer21 at the final prompt token. A first21-layer backbone with its final norm removed exactly matched the full model's intermediate state in the truncation check (max absolute difference0). Generic features use Qwen2.5-1.5B-Instruct layer28. PCA128/scalers/vocabularies fit training data only. The matched nonlinear head is LayerNorm→128-unit GELU/dropout→scalar logit.",
        "",
        f"LoRA actually trained **{training['candidates'][training['lora_selected']]['trainable_parameters']:,} parameters** across adapters plus that head; base weights stayed frozen. Rank8/alpha16 adapters cover attention/MLP projections. The head starts from the trained frozen MLP. Two predefined learning rates each ran3 epochs; validation chose `{training['lora_selected']}`. Nonzero learned adapter norms and losses are saved in `student/training_metadata.json`. The original solver remains unchanged. LoRA runtime here is unmerged; merging may reduce its deployment overhead.",
        "",
        "A pre-test amendment added direct mixed-group classifiers on the same math/TF-IDF features. They test a useful mathematical distinction: plugging an approximate mean success rate into a nonlinear group-probability formula need not be optimal. Their targets/metrics are kept separate from success prediction. A train-only length regressor and a cost-only baseline check whether gains merely come from shorter generations. Ranking reserves10% uniform exploration.",
        "",
        f"Validation selected cheap policy `{lock['chosen_cheap']}` and neural policy `{lock['chosen_neural']}`. The full prediction table and its SHA256 were locked before test generation. No test-based policy replacement was made.",
        "",
        "## Success approximation results",
        "",
        "| Model | Validation Brier | Test Brier ↓ | Test success AUROC |",
        "|---|---:|---:|---:|",*method_table,
        "",
        "![Prediction accuracy](figures/prediction_brier.png)",
        "",
        "Paired question-bootstrap differences (2000 replicates); negative favors LoRA. These intervals hold the fitted models fixed and do not account for training-seed variation.",
        "",
        "| Comparison | Brier difference | Exploratory 95% CI |",
        "|---|---:|---:|",*comparisons,
        "",
        "![Adaptation curve](figures/adaptation_curve.png)",
        "",
        f"The frozen MLP and LoRA prediction rankings have Spearman correlation **{calibration['test']['frozen_lora_rank_spearman']:.4f}** on test. Their mean predictions are {calibration['test']['mean_prediction']['frozen_mlp']:.2%} and {calibration['test']['mean_prediction']['lora_selected']:.2%}, versus actual success {calibration['test']['actual_success']:.2%}. This is consistent with LoRA mostly increasing confidence without improving ordering at this label budget; it does not identify a causal internal mechanism. Calibration bins and validation error examples are saved in `calibration_diagnostics.json`.",
        "",
        "## Application test1: held-out token-budget replay",
        "",
        "All policies use the same two saved four-answer groups per test question. They order questions without seeing outcomes. The replay charges actual output-token lengths and measured predictor overhead converted using training/validation generation throughput. The single boundary group is linearly interpolated for budget curves. This is an additive token proxy; it is not measured end-to-end GPU runtime and omits direct per-prompt prefill accounting. The live test below addresses that limitation.",
        "",
        "| Locked policy | Validation useful groups at half budget | Test useful groups at half budget |",
        "|---|---:|---:|",*replay_table,
        "",
        "![Replay](figures/replay_utility.png)",
        "",
        "Paired question-resampling intervals and all unselected diagnostic policies are in `test_results.json`. Subject retention and mixed-group counts at half budget are in `coverage.csv`; selection intentionally changes the sampled distribution, and no claim of preserved long-tail learning is made.",
        "",
        f"Pre-grading G=8 sensitivity check: mixed-group prevalence is {test['group8_sensitivity']['mixed_group_rate']:.2%}. At half budget, uniform collects {test['group8_sensitivity']['policies']['constant/uniform']['useful_at_half_budget']:.1f} groups, locked cheap ranking {test['group8_sensitivity']['policies'][lock['chosen_cheap']]['useful_at_half_budget']:.1f}, and locked neural mode {test['group8_sensitivity']['policies'][lock['chosen_neural']]['useful_at_half_budget']:.1f}. No policies were reselected; success predictors use m8(p), and direct G4 predictors keep their ranking score without a calibrated G8 probability claim. This is a secondary robustness check, not a G16/full-RL experiment.",
        "",
        "## Application test2: fresh generation and warm runtime",
        "",
        "Three independent sampler seeds per locked policy; candidate pool400, batch16 questions×4 answers, stop after a completed batch reaches24 mixed groups or160 questions. Every generated answer is charged; every mixed group in the final batch counts. Because some runs may hit the cap, compare groups/second rather than treating capped runs as completed time-to-target measurements.",
        "",
        "| Policy | Questions generated, all runs | Mixed groups | Charged warm seconds | Mixed groups/second | Target reached |",
        "|---|---:|---:|---:|---:|---:|",*live_table,
        "",
        "![Live collection throughput](figures/live_throughput.png)",
        "",
        "Dots show individual sampler repetitions. The hatched length-only bar, when present, is the explicitly post-hoc control described below; it did not replace the locked policies.",
        "",
        "Generation and local grading are executed live. Predictor scores are precomputed and their full-pool runtime is charged using a separate same-H100 measurement plus local text-feature time. Thus this is a measured-component warm-service benchmark, not a deployed end-to-end serving stack. Model loading, remote RPC and artifact persistence are excluded from warm charged time; RPC including cold start is recorded separately. Three repetitions show sampler variability but are too few for a strong standalone runtime significance claim.",
        "",
        "One Modal client connection timed out during collection. The failed app was verified stopped with zero tasks. Completed policy results and cached batches were recovered under their original keys and seeds, with no method changes or repeated committed generation. See `infrastructure_incident.json`; raw timing components remain attached to the batches that produced them.",
        "",
        "## Upfront cost and amortization",
        "",
        f"New training/validation label generation took **{fit_seconds:.1f}s** of recorded H100 generation time. The complete student experiment took **{training['seconds']:.1f}s**, including feature extraction, candidate training/validation and predictor benchmarking; held-out test-label generation took another {test_seconds:.1f}s for research evaluation. These are recorded work components, not Modal billing totals; startup/cache/idle intervals can add cost.",
        "",
        f"Uniform collection cost {uniform_per:.3f}s per mixed group; the selected neural policy cost {neural_per:.3f}s. The estimated saving is {saving:+.3f}s/group in this warm benchmark. Conservative pilot-wide break-even counts are recorded in `amortization.json`: about **{count_fmt(amortization['break_even_mixed_groups_student_work_only'])}** mixed groups for student work alone, or **{count_fmt(amortization['break_even_mixed_groups_including_fresh_fit_labels'])}** including fresh fit-label acquisition. A null break-even means there was no measured saving. Do not call labels free unless they genuinely reuse already-required rollouts under the same policy.",
        "",
        f"The winning model does not require the rejected LoRA runs. Subtracting their timed candidate work leaves an upper bound of **{non_lora_bound:.1f}s** for the remaining student job, which still includes both feature-model extraction, head hyperparameter search and other benchmarking. With genuinely reused outcome labels, that bound amortizes after about **{count_fmt(amortization['break_even_frozen_work_upper_bound_with_reused_labels'])}** mixed groups for the selected frozen MLP. This is an upper-bound accounting diagnostic, not an independently timed minimal training recipe. Per-job savings do not mean the research run itself saved total compute; fresh labels and model exploration were paid upfront.",
        "",
        "## What the experiment can and cannot establish",
        "",
        "The useful claim to assess is an accuracy–compute tradeoff for a fixed stochastic solver, not privileged self-knowledge. The LoRA comparison tests whether updating the student representation helps at this label budget. The operational comparison tests whether even an imperfect approximation can save rollout collection work beyond lexical and cost-only alternatives. Neither requires predicting every individual random answer.",
        "",
        "Limitations: one relatively small/older solver family and one MATH workload; only 1000 training questions and one LoRA seed; few samples per question; automated grading is fallible; hand-provided metadata is a diagnostic baseline; live timing is warm and component-based; no actual policy-gradient training has been run. An RL solver changes during training, so a screening model trained on an earlier policy must be refreshed and checked for drift. These results do not establish a novel method or preserved subject/long-tail learning.",
        "",
        "## Reproduction and artifacts",
        "",
        "See `README.md` for exact command order. Protocol, pre-test amendment, manifest, prediction lock and all raw/graded generations are saved. Selected adapter/head weights are in `student/selected_adapter/`; all candidate weights remain in the private Modal cache. Main machine-readable results: `fit_results.json`, `test_results.json`, `live_benchmark_results.json`, `amortization.json`, `integrity_checks.json`. This folder is separate from the first pilot and the original proposal was not edited.",
    ]
    if (ROOT/"posthoc_cost_control_results.json").exists():
        extra_result=json.loads((ROOT/"posthoc_cost_control_results.json").read_text());extra=extra_result["aggregates"]["cost_control"];reached=sum(r["target_reached"] for r in extra_result["runs"] if r["policy"]=="cost_control")
        lines.extend(["","## Post-hoc runtime control: length prediction without success prediction","",f"A cost-only screen was added after observing long-tail batch latency. It uses the already fitted length regressor, no new fitting and no success signal. Across three sampler seeds it collected {extra['total_mixed_groups']} mixed groups from {extra['total_questions']} questions in {extra['total_charged_seconds']:.2f} charged seconds: **{extra['mixed_groups_per_second']:.3f} groups/s**, or **{extra['throughput_relative_uniform']:.2f}× uniform**. It reached the 24-group target in {reached}/3 runs; capped runs remain in the throughput totals. It is a diagnostic, not a replacement for the original locked cheap policy. Compare against the primary neural throughput {direct['neural']['mixed_groups_per_second']:.3f} groups/s. This control challenges attributing all savings to predicting success, rather than merely choosing shorter work."])
    if (ROOT/"ablation_results.json").exists():
        ab=json.loads((ROOT/"ablation_results.json").read_text())
        lines.extend(["","## Post-hoc adapter/head ablation","","Toggle adapters independently of the frozen/updated MLP head, with no retraining or policy selection. Reproducing the original frozen and LoRA predictions also checks saved-checkpoint integrity. These combinations were not used to pick a new test winner.","","| Backbone | Head | Test Brier | Mean predicted success |","|---|---|---:|---:|"])
        for key,b,h in [("base_frozen_head","Base","Frozen"),("base_updated_head","Base","Updated"),("adapter_frozen_head","LoRA","Frozen"),("adapter_updated_head","LoRA","Updated")]:
            r=ab["splits"]["test"][key];lines.append(f"| {b} | {h} | {r['brier']:.4f} | {r['mean_prediction']:.2%} |")
        lines.extend(["",f"Maximum absolute reproduction errors: frozen `{ab['max_reproduction_error']['frozen']:.2g}`, LoRA `{ab['max_reproduction_error']['lora']:.2g}`. Full validation/test diagnostics are in `ablation_results.json`."])
        lines.extend(["","Both the updated head on the original backbone and the adapters with the original head increase mean confidence and worsen test Brier in this diagnostic. Their joint change further increases confidence while preserving almost the same question ordering. This supports stopping further LoRA tuning under the present label budget; it does not establish that adaptation cannot help with other supervision, data scales or solvers."])
    (ROOT/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({"report":str(ROOT/"REPORT.md"),"neural_relative_uniform":neural_ratio,"cheap_relative_uniform":cheap_ratio,"adaptation":adaptation,"amortization":amortization},indent=2))


if __name__=="__main__":main()
