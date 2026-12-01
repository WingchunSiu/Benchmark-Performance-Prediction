"""Aggregate-only report section for the authorized predictor input repair."""
import json
from pathlib import Path


def report_lines(directory):
    path=Path(directory)/'alignment_results.json'
    if not path.exists():
        return []
    r=json.loads(path.read_text())
    suites=['gpqa_diamond','mmlu_near','mmlu_broad','mmlu_covered_tiny']
    methods=['logistic_score','logistic_nll','mlp_score','mlp_nll','source_rate','source_subject_rate']
    lines=[
        '## Unified predictor readout: repair regression', '',
        '[Fixed repair protocol](aligned_readout_protocol.json), [implementation](alignment_core.py), '
        '[aggregate results](alignment_results.json). The user authorized a common predictor format '
        'while retaining the solver’s official answering protocol. This follow-up uses already '
        'observed questions and a diagnosis-informed repair; it is regression evidence, not a new '
        'independent confirmation.', '',
        '**Observed outcome:** at the full source budget, GPQA’s official score remains 28.28%. '
        'The score-selected logistic forecast changes from 49.92% to 38.01%, reducing its absolute '
        'score error from 21.64 to 9.73 pp. The score-selected MLP changes from 72.75% to 22.80%, '
        'reducing error from 44.47 to 5.48 pp and changing overestimation into underestimation. '
        'All 439 MMLU per-question forecasts, for every method and seed, remain exactly unchanged.', '',
        'The equal-suite primary error on MMLU near and GPQA falls from 13.45 to 7.49 pp for logistic '
        'and 26.90 to 7.41 for MLP. MLP-minus-logistic is −0.09 pp with a conditional paired interval '
        '[−4.86, +6.25]; this comparison does not separate the two heads clearly. The unchanged '
        'source-rate comparator has 10.38 pp primary error. At 128 source labels, GPQA forecasts '
        'drop from roughly 100% to 40.79% (logistic) and 38.76% (MLP), but primary errors remain '
        '13.54 and 13.41 pp versus 9.70 for source rate.', '',
        '### What is normalized, and what is retained?', '',
        'For raw completion input, retain the complete prompt text. For the supported single-user '
        'chat input, retain its exact content without native chat control tokens. Append '
        '`Answer: Let\'s think step by step.` after a newline only when that fixed ending is absent. '
        'All question text, options, instructions and official demonstrations are preserved. '
        'Multi-message or non-text inputs are rejected explicitly rather than silently dropping '
        'their conditions. Every supported input ends at the same token ID 13.', '',
        'This is a predictor-only auxiliary prefill. It does not alter GPQA’s solver chat input, '
        'MMLU’s solver completion input, generation settings, option order, grader or saved outcomes. '
        'All 2,183 source prompts already satisfy the normalization and remain byte-identical, '
        'so the existing source-fitted scaler, heads, hyperparameters and checkpoints are reused. '
        'The 439 MMLU inputs also remain byte-identical. GPQA canonical features from the diagnostic '
        'are reused after verifying their extraction definition and artifact hashes. No new fit, '
        'GPU forward or answer generation was needed for this regression.', '',
        '### All budgets and selection rules', '',
        'Errors are averaged across individual fits, not measured on an ensemble. '
        'Score-selected heads remain the primary comparison. NLL-selected controls were fixed '
        'before the original test and are retained without selecting a new winner on GPQA.', '',
        '| Source labels | Head / source-dev selection | GPQA predicted %, before → after | GPQA AE pp, before → after | Primary MAE pp, before → after |',
        '|---:|---|---:|---:|---:|',
    ]
    for budget,modes in r['summaries'].items():
        for method in methods:
            old=modes['original'][method];new=modes['aligned'][method]
            a=old['suites']['gpqa_diamond'];b=new['suites']['gpqa_diamond']
            lines.append(f"| {budget} | {method} | {100*a['predicted']:.2f} → {100*b['predicted']:.2f} | {a['score_error_pp']:.2f} → {b['score_error_pp']:.2f} | {old['primary_mae_pp']:.2f} → {new['primary_mae_pp']:.2f} |")
    lines += ['',
        'The full-budget NLL-selected logistic control estimates GPQA at 27.00% (1.28 pp error) '
        'and has 4.17 pp primary error after alignment. This is reported as an already fixed '
        'control; the experiment does not reselect the tuning rule from this target result.', '',
        '| Source labels | Aligned method | Suite | Actual % | Predicted % | Score AE pp | Subject MAE pp | NLL | AUROC |',
        '|---:|---|---|---:|---:|---:|---:|---:|---:|']
    for budget,modes in r['summaries'].items():
        for method in methods:
            for suite in suites:
                m=modes['aligned'][method]['suites'][suite]
                lines.append(f"| {budget} | {method} | {suite} | {100*m['actual']:.2f} | {100*m['predicted']:.2f} | {m['score_error_pp']:.2f} | {m['subject_mae_pp']:.2f} | {m['nll']:.4f} | {m['auroc']:.3f} |")
    lines += ['',
        '### Paired uncertainty and seed variation', '',
        'These intervals resample paired questions within each fixed suite/subject, conditional '
        'on the saved heads and the chosen repair. They do not correct for previous inspection '
        'of GPQA or quantify generalization to a new benchmark.', '',
        '| Source labels | Comparison | Scope | AE difference pp | Conditional 95% interval pp |',
        '|---:|---|---|---:|---|']
    for budget,comparisons in r['comparisons'].items():
        for name,value in comparisons.items():
            entries=value.items() if name.startswith('aligned_minus_original') else [('primary',value)]
            for scope,row in entries:
                lo,hi=row['ci95']
                lines.append(f"| {budget} | {name} | {scope} | {row['delta_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines += ['', '| Source labels | Aligned method | Primary MAE by saved seed pp |',
              '|---:|---|---|']
    for budget,modes in r['summaries'].items():
        for method in methods[:4]:
            values=modes['aligned'][method]['primary_by_seed']
            lines.append(f'| {budget} | {method} | '+', '.join(f'{v:.3f}' for v in values)+' |')
    cost=r['cost']
    lines += ['', '### Integrity, costs and belief update', '',
        f"All {len(r['checks'])} remote checks passed; four local reader-contract tests passed. "
        'Existing official outcomes, original prediction vectors, fit artifacts and the original '
        'results JSON retain their hashes. The pipeline recomputes normalized predictions and checks '
        'the identical-input MMLU values to within 2e-6 before reusing the exact original cached '
        'MMLU outputs. This is numerical reuse of the same computation, not target-based calibration.', '',
        f"The CPU normalization/prediction stage took {cost['seconds']:.2f} s including verification and "
        'loading all heads. There were zero new fits, forwards or answers. The reused canonical GPQA '
        f"prefill cost was {cost['canonical_gpqa_extraction_seconds']:.3f} s for 198 questions / "
        f"{cost['canonical_gpqa_prompt_tokens']:,} prompt tokens on one A100-80GB, excluding model startup. "
        'That extraction cost still applies when deploying the reader on new questions. Raw normalized '
        'prompts, arrays and predictions remain in the existing Modal run’s `aligned_readout` directory.', '',
        'The expected reduction in GPQA bias and preservation of MMLU predictions are observed. '
        'Retain this explicit reader normalization as the candidate repair. Its measured improvement '
        'is principally a score-level bias reduction: GPQA AUROC remains near chance, 0.489 for '
        'full-budget score-selected logistic and 0.493 for MLP. Better mean estimates therefore do '
        'not establish improved identification of which GPQA questions will be solved. MMLU near '
        'retains AUROC about 0.66, showing that the prior reader did carry some within-format '
        'question information. New-task confirmation remains unrun.', '',
        '### Review of previously tested nonlinear heads', '',
        'The following are historical **subject-score MAE** comparisons, not the new equal-suite '
        'primary metric. Source counts refer to training labels; those experiments also had their '
        'own development labels. None tested the canonical GPQA reader implemented here.', '',
        '| Historical method | Relevant observed comparison | Meaning for this follow-up |',
        '|---|---|---|',
        '| [Two-expert residual MoE](../../../coverage_readouts/moe/RESULTS.md) | 1.7B mixed-source, 600 train: linear 9.98 pp versus MoE 10.02 pp on biology/physics (fixed primary seed). | A 260-parameter gate plus affine corrections on PCA64; it did not add a deeper task representation. Overall results did not show a stable improvement. |',
        '| [Domain experts, 600 train](../../../coverage_readouts/domain_experts/FINDINGS.md) | 1.7B biology/physics: 9.98 → 8.33 pp; covered subjects: 1.50 → 2.48 pp. | Full-vector experts have a positive transfer point estimate with a same-domain tradeoff. |',
        '| [Domain experts, 2,100 train](../../../coverage_readouts/training_scale/FINDINGS.md) | 1.7B biology/physics: 8.09 → 5.54 pp; covered subjects: 2.21 → 2.75 pp. Shift NLL is .6591 → .6588. At 8B, shift MAE is 4.75 → 4.96 pp. | The 1.7B score-error gain is meaningful historical evidence to revisit; NLL alone barely changes. It is not a demonstrated GPQA or universal MoE gain. |',
        '| [Bilinear interactions](../../../coverage_readouts/nonlinear_heads/FINDINGS.md) | 1.7B mixed source: 9.98 → 10.00 pp. | Low-rank nonlinear corrections did not improve this comparison. |',
        '| [LightGBM and R-Drop](../RESULTS.md) | Three old MMLU suites: logistic 6.17, MLP 6.16, LightGBM 6.97, R-Drop MLP 6.68 pp. | Nonlinearity alone did not consistently improve score transfer; all were source-dev selected under their historical protocols. |',
        '',
        'A domain-expert comparison has more specific positive historical support than restarting '
        'the small residual-MoE architecture. The relevant next test would match the cleaned source '
        'labels, canonical reader, development selection and target suites. No MoE was fitted or '
        'selected in the current two-head repair. Greater head complexity remains an empirical '
        'hypothesis, while the current format correction addresses a directly measured failure.', '']
    assert all(r['checks'].values())
    return lines
