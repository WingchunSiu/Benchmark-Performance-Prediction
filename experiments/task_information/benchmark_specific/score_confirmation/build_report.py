"""Render locked aggregate results; does not read examples or predictions."""
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def debug_report_lines():
    geometry_file = HERE / 'debug_geometry.json'
    probe_file = HERE / 'debug_format_probe.json'
    if not geometry_file.exists() or not probe_file.exists():
        return []
    geometry = json.loads(geometry_file.read_text())
    probe = json.loads(probe_file.read_text())
    mean = lambda xs: sum(xs) / len(xs)
    lines = [
        '## Why GPQA is overestimated: targeted diagnosis', '',
        'This follow-up was requested after the score results were discussed. '
        '[Diagnostic protocol](debug_protocol.json), [geometry and head analysis](debug_geometry.json), '
        '[paired format probes](debug_format_probe.json). No model was fitted, no new answer was '
        'generated, and the original forecast/outcome arrays and official scores were unchanged.', '',
        '**Finding:** the user’s proposed familiar-success-neighborhood explanation is not supported '
        'by the measured distances and neighbor outcomes. A concrete sensitivity mechanism is supported: '
        'the same source text, moved from the raw completion prompt to the GPQA-style Qwen chat template, '
        'changes the 128-label MLP mean forecast from 43.77% to 96.73%. Appending the source answer '
        'prefix after that chat template brings it to 47.60%. The corresponding logistic values '
        'are 43.71%, 95.75%, and 45.80%. No question, option, or example answer changes in this pair.', '',
        'On the full GPQA set, the full-budget MLP produces 72.75% with the original chat input, '
        '36.95% after adding the source answer prefix to that chat input, and 22.80% on raw official '
        'user text followed by the prefix. Full-budget logistic gives 49.92%, 43.43%, and 38.01%, '
        'respectively. These outputs establish strong wrapper/endpoint sensitivity while preserving '
        'question content; they are not fresh method-selection or official-score gains.', '',
        '**Belief update:** the format-sensitivity prediction was borne out, with particularly large '
        'effects for the 128-label heads. Treating final-token states from these different prompt '
        'structures as directly interchangeable is a weak assumption in the current design. '
        'The few-label fit also overfits source outcomes and extrapolates strongly along its learned '
        'success direction. Changing the endpoint does not establish accurate transfer by itself: '
        'demonstrations, instructions, difficulty and domain still differ. The next discriminating '
        'repair is a consistent predictor readout/input treatment across formats, with original '
        'solver evaluation untouched and confirmation on unobserved tasks. That repair has not '
        'been trained or validated here.', '',
        '### Are these close to successful training cases?', '',
        'Nearest neighbors are measured against the corresponding training subset, never dev or '
        'query labels. Standardized Euclidean distances below are divided by sqrt(2048); raw cosine '
        'distance is 1 minus cosine similarity. Distances should be compared within a metric.', '',
        '| Source labels | Queries | Mean closest cosine distance | Mean closest standardized distance | Success fraction in closest 20, cosine | Success fraction in closest 20, standardized |',
        '|---:|---|---:|---:|---:|---:|',
    ]
    for budget, groups in geometry['budgets'].items():
        for group in ['source_dev','mmlu_near','gpqa_diamond']:
            r=groups[group]['neighborhoods']; a=r['raw_cosine']; b=r['standardized_euclidean']
            lines.append(f"| {budget} | {group} | {a['closest_distance']['mean']:.4f} | {b['closest_distance']['mean']:.4f} | {100*a['nearest20_success_rate']['mean']:.2f}% | {100*b['nearest20_success_rate']['mean']:.2f}% |")
    lines += ['',
        'Source training success rates are 43.75% (96 training examples) and 44.07% (2,015). '
        'GPQA is much farther from source examples under both metrics, and its neighbors are not '
        'enriched for successful cases relative to those rates. Its mean vector is slightly closer '
        'to the successful than the failed class centroid, but both distances are large. '
        'The evidence favors extrapolation far outside the source cloud over a familiar success neighborhood.', '',
        '### What does the learned head do there?', '',
        '| Source labels | Head, score-selected | Train AUROC | Dev AUROC | GPQA AUROC | GPQA prediction on correct answers | GPQA prediction on wrong answers |',
        '|---:|---|---:|---:|---:|---:|---:|']
    for budget,groups in geometry['budgets'].items():
        for method in ['logistic_score','mlp_score']:
            values={g:groups[g]['predictions'][method] for g in ['source_train','source_dev','gpqa_diamond']}
            auc=[mean([r['auroc'] for r in values[g]]) for g in values]
            success=mean([r['mean_on_success'] for r in values['gpqa_diamond']])
            failure=mean([r['mean_on_failure'] for r in values['gpqa_diamond']])
            lines.append(f"| {budget} | {method} | {auc[0]:.3f} | {auc[1]:.3f} | {auc[2]:.3f} | {100*success:.2f}% | {100*failure:.2f}% |")
    lines += ['',
        'At 128 labels, score-selected heads separate all 96 training outcomes, but their GPQA '
        'scores do not discriminate successful from failed answers. The logistic weight norm is '
        '0.600 under score selection versus 0.0445 under NLL selection. Its GPQA mean-logit '
        'decomposition is −0.411 at the source mean plus +6.403 from the GPQA mean feature shift, '
        'yielding +5.992. This exactly describes a large displacement along the learned success '
        'direction; it does not require proximity to any successful training example.', '',
        'The smallest-source-scale quartile contributes −1.333 to that +6.403 shift; the '
        'largest-scale quartile contributes +4.831. Thus a simple account in which tiny source '
        'standard deviations alone inflate positive logits is not supported by this decomposition. '
        'At full budget, stronger selected regularization gives a much smaller logistic shift: '
        '−0.241 + 0.237 = −0.003, corresponding to forecasts near 50%.', '',
        '### Same question content, changed wrapper or readout suffix', '',
        'All 198 GPQA inputs and 96 fixed source training inputs are paired within their respective '
        'families. The source sample is the original outcome-blind 96-example training subset. '
        '`answer_prefix` appends `Answer: Let\'s think step by step.` after a newline. '
        'Source original prompts already end in this text. Chat wrappers use the same Qwen '
        'non-thinking template as the original GPQA run. Body text, options and demonstrations '
        'are preserved within each family.', '',
        '**These columns are frozen-head outputs under custom prefill interventions, not improved '
        'official benchmark scores.** Answers under the changed prompts were not generated.', '',
        '| Source labels | Input variant | Logistic, score selection % | Logistic, NLL selection % | MLP, score selection % | MLP, NLL selection % |',
        '|---:|---|---:|---:|---:|---:|']
    methods=['logistic_score','logistic_nll','mlp_score','mlp_nll']
    for budget, variants in probe['variants'].items():
        for name,row in variants.items():
            values=[100*mean(row['methods'][m]['mean_by_seed']) for m in methods]
            lines.append(f'| {budget} | {name} | '+' | '.join(f'{v:.2f}' for v in values)+' |')
    lines += ['', '### Mean-shift sensitivity and outcome audit', '',
        'A second custom probe removes each target suite’s mean standardized feature vector '
        'while keeping its per-question residuals. This uses unlabeled target features, and is '
        'reported as a sensitivity analysis, without selecting or validating a new estimator.', '',
        '| Source labels | Head, score-selected | Original GPQA prediction % | Mean-shift removed % |',
        '|---:|---|---:|---:|']
    for budget,groups in geometry['budgets'].items():
        g=groups['gpqa_diamond']
        for method in ['logistic_score','mlp_score']:
            original=mean([r['mean'] for r in g['predictions'][method]])
            centered=mean(g['mean_shift_removed_predictions'][method])
            lines.append(f'| {budget} | {method} | {100*original:.2f} | {100*centered:.2f} |')
    lines += ['',
        'Of 198 original GPQA responses, the unchanged official regex extracts an answer for 182: '
        '56 correct and 126 wrong. Sixteen are unparsed, including 11 that reach the generation '
        'limit. Their original official zeros are retained. The large gap therefore also exists '
        'among responses with a successfully extracted answer; no alternative scoring was applied.', '',
        'All saved heads’ predictions were recomputed. Live extraction of unchanged source/GPQA '
        'prompts agrees with their cached representations; exact per-anchor similarity checks '
        'and all per-seed paired forecast changes are in the aggregate JSON. '
        f"The prefill diagnostic took {probe['seconds']:.2f} s including loading and head evaluation, "
        'on one A100-80GB. New arrays remain under the original Modal run’s '
        '`overestimation_debug` directory.', '']
    return lines


def main():
    result = json.loads((HERE / 'results.json').read_text())
    protocol = json.loads((HERE / 'protocol.json').read_text())
    fit = result['source_fit']
    summaries = result['summaries']
    suites = ['mmlu_near', 'gpqa_diamond', 'mmlu_broad', 'mmlu_covered_tiny']
    methods = ['source_rate', 'source_subject_rate', 'logistic_nll', 'logistic_score', 'mlp_nll', 'mlp_score']
    lines = [
        '# Fresh 1.7B score-transfer confirmation',
        '',
        'Completed November 28, 2026. [Registered protocol](protocol.json), '
        '[preflight](preflight.json), [locked aggregate results](results.json).',
        '',
        'The original prospective results below are preserved. The subsequent authorized '
        '[unified-reader repair](#unified-predictor-readout-repair-regression) has its own '
        'before/after comparisons and unchanged official outcomes.',
        '',
        '## Findings and belief update',
        '',
        'At 2,183 source labels, score-selected logistic improves primary score MAE from 21.70 to '
        '13.45 pp versus its matched NLL-selected head (difference −8.25 pp, conditional 95% interval '
        '[−8.77, −7.34]). The two selection rules choose the same full-budget MLP, with 26.90 pp MAE. '
        'MLP therefore increases primary error by 13.45 pp relative to score-selected logistic '
        '([11.93, 14.76]); the registered MLP improvement did not replicate.',
        '',
        'Source-rate transfer has 10.38 pp primary MAE at the full budget. On MMLU near, its error '
        'is 5.39 pp versus 5.26 for score-selected logistic and 9.33 for MLP. On GPQA, the official '
        'score is 28.28%; logistic predicts 49.92% and MLP 72.75%. The 128-label score-selected heads '
        'predict roughly 99.5–99.9% on GPQA. On the registered secondary broad MMLU suite, MLP reduces '
        'error to 9.78 pp versus logistic 15.15 and source rate 16.84. Preserve this heterogeneous '
        'pattern rather than selecting target suites after the result.',
        '',
        'The experiment supports evaluating by score error: score-based selection can improve it '
        'even when source-dev NLL worsens. It also shows that source-only score selection is not '
        'consistently transferable: at 128 labels it worsens primary error for both heads. '
        'The low-confidence forecast of a 1 pp MLP benefit is revised downward; few source labels '
        'did not provide precise cross-benchmark scores with these heads. Keep source-label reuse '
        'as the research question, and treat target-suite transfer as the property to establish.',
        '',
        'A subsequent, unrun method-selection change would use held-out source subjects to model '
        'the intended transfer at development time, while reserving a new untouched target for '
        'confirmation. These evaluated questions are now observed evidence and cannot be reused '
        'as a fresh confirmation. No new head, prompt change, target calibration or parameter sweep '
        'was used to rescue the result.',
        '',
        '## Question and registered comparison',
        '',
        'Can outcomes from one fixed checkpoint on source mathematics, chemistry and engineering '
        'support score estimates on related, unmeasured tasks? The unchanged Qwen3-1.7B solver supplies '
        'its last-token, final-normalized prefill state. Only a logistic or 256-unit MLP head is fitted. '
        'Source labels include development labels; target outcomes are used only for final evaluation. '
        'All predictions were locked before any fresh full answer was generated.',
        '',
        'The primary metric is the equal mean of whole-suite absolute score errors on MMLU near and '
        'GPQA-Diamond, averaged over three fits. It is not subject MAE or the error of an ensemble. '
        'The primary budget is 2,183 source outcomes; 128 outcomes is the registered few-label comparison. '
        'Both selection rules use the same BCE training trajectories and source-only development data. '
        'Score selection minimizes equal-source-subject MAE; NLL selection minimizes macro NLL.',
        '',
        'The pre-run prediction was a low-confidence improvement of roughly 1 pp for score-selected MLP '
        'over score-selected logistic at the full budget. GPQA and the 128-label setting were explicitly uncertain.',
        '',
        '## Whole-suite score errors',
        '',
        'All error columns are percentage points; lower is better. All registered methods and suites are shown.',
        '',
        '| Source labels | Method / selection | Primary MAE | MMLU near | GPQA Diamond | MMLU broad | Covered 9 |',
        '|---:|---|---:|---:|---:|---:|---:|',
    ]
    for budget, models in summaries.items():
        for method in methods:
            row = models[method]
            values = [row['primary_mae_pp']] + [row['suites'][s]['score_error_pp'] for s in suites]
            lines.append(f'| {budget} | {method} | ' + ' | '.join(f'{v:.3f}' for v in values) + ' |')
    lines += ['', '## Actual and predicted scores', '',
              'Predicted scores below are means across the three fitted heads, for readability. '
              'The error table above averages each fit’s error separately.', '',
              '| Suite | Questions | Actual % | 128 logistic % | 128 MLP % | 2183 logistic % | 2183 MLP % |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for suite in suites:
        actual = result['official_scores'][suite]
        values = [100 * summaries[b][m]['suites'][suite]['predicted']
                  for b in ['128', '2183'] for m in ['logistic_score', 'mlp_score']]
        lines.append(f"| {suite} | {actual['n']} | {100 * actual['score']:.3f} | " +
                     ' | '.join(f'{v:.3f}' for v in values) + ' |')
    lines += ['', '## Paired comparisons and fitting variability', '',
              'Differences are first minus second in primary MAE. Intervals resample questions within '
              'each fixed suite and subject, conditional on the fixed source set and fitted models. '
              'They do not measure variation across unseen benchmarks or newly sampled source sets.', '',
              '| Source labels | Contrast | Difference pp | Conditional 95% interval |',
              '|---:|---|---:|---|']
    for budget, comparisons in result['comparisons'].items():
        for name, row in comparisons.items():
            lo, hi = row['ci95']
            lines.append(f"| {budget} | {name.replace('__minus__', ' − ')} | {row['delta_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines += ['', '| Source labels | Method | Primary errors by fitting seed (pp) |',
              '|---:|---|---|']
    for budget, models in summaries.items():
        for method in methods[2:]:
            values = models[method]['primary_mae_by_seed']
            lines.append(f"| {budget} | {method} | " + ', '.join(f'{v:.3f}' for v in values) + ' |')
    lines += ['', 'Logistic is deterministic here: its repeated entries are the same fitted head, '
              'not three independent fits. MLP uses three initialization/data-order seeds on identical '
              'source identities. Source-subset sampling variability is not estimated in this run.',
              '', '## Source-only selection', '',
              '| Source labels | Head | Rule | C reference / weight decay | Epoch | Dev subject MAE pp | Dev macro NLL |',
              '|---:|---|---|---:|---:|---:|---:|']
    for budget, methods_ in fit['selections'].items():
        for method, rules in methods_.items():
            for rule, row in rules.items():
                lines.append(f"| {budget} | {method} | {rule} | {row['config_value']:g} | {row.get('epoch', '—')} | {row['dev_subject_mae_pp']:.3f} | {row['dev_macro_nll']:.5f} |")
    lines += ['', 'Full budget: 2,015 train + 168 dev. Few-label budget: 96 train + 32 dev. '
              'The source empirical-rate comparator uses all paid train and dev outcomes. '
              'The subject-rate comparator additionally uses subject identity where a matching source subject exists, '
              'and otherwise uses the source overall rate. Neural/logistic heads receive no subject ID.',
              '', '## Subject-score and probability diagnostics', '',
              '| Source labels | Method | Suite | Subject MAE pp | NLL | Brier |',
              '|---:|---|---|---:|---:|---:|']
    for budget, models in summaries.items():
        for method in methods:
            for suite in suites:
                row = models[method]['suites'][suite]
                lines.append(f"| {budget} | {method} | {suite} | {row['subject_mae_pp']:.3f} | {row['nll']:.5f} | {row['brier']:.5f} |")
    lines += ['', 'Per-subject counts, actual scores, predicted scores and seed-specific metrics are '
              'preserved in `results.json → all_metrics`.', '', '## Direct target sampling', '',
              'This is a separate strategy that buys target labels, with zero source labels. '
              'Each entry is 5,000 uniform draws without replacement from the fixed evaluated suite. '
              'It measures error against that finite suite’s recorded score, not uncertainty for a wider population. '
              'The predictor instead purchases source labels once and uses zero target outcomes.', '',
              '| Target suite | Target labels | Sampling MAE pp | Sampling RMSE pp |',
              '|---|---:|---:|---:|']
    for suite, budgets in result['target_sampling'].items():
        for budget, row in budgets.items():
            lines.append(f"| {suite} | {budget} | {row['mae_pp']:.3f} | {row['rmse_pp']:.3f} |")
    cost = result['cost']
    lines += ['', '## Measured computation', '',
              f"All candidate fitting across both budgets took {fit['seconds']:.2f} s on one A100-80GB, "
              'using cached source features. Source answer acquisition and feature extraction are reused '
              'historical costs, not included in that fit timer.', '',
              '| Target suite | Questions | HF prefill + feature export seconds | Prompt tokens |',
              '|---|---:|---:|---:|']
    for suite, row in cost['prefill']['by_suite'].items():
        lines.append(f"| {suite} | {row['n']} | {row['seconds']:.3f} | {row['prompt_tokens']} |")
    mmlu = cost['mmlu_generation']['categories']
    gpqa = cost['gpqa_generation']
    lines += ['', f"HF extraction stage including model loading: {cost['prefill']['seconds']:.2f} s. "
              f"CPU prediction stage including loading all heads and producing all 28 vectors: {cost['prediction']['seconds']:.2f} s. "
              'That is not a per-head latency benchmark.', '',
              f"vLLM full MMLU generation: {sum(r['seconds'] for r in mmlu.values()):.2f} s, "
              f"{sum(r['generated_tokens'] for r in mmlu.values()):,} generated tokens for 439 answers. "
              f"GPQA: {gpqa['seconds']:.2f} s and {gpqa['generated_tokens']:,} generated tokens for 198 answers. "
              f"GPQA reference-evaluator replay took {gpqa['grading_seconds']:.2f} s including dataset loading. "
              'Generation timers exclude model startup. HF and vLLM use different batching/runtime paths; '
              'these measured components do not establish a matched end-to-end speedup. '
              'Head training and source labeling can be amortized over additional target suites; '
              'a new checkpoint requires accounting for its own source outcomes.', '',
              '## Post-result feature audit', '',
              'The separate [read-only audit](transfer_diagnostic.json) recomputes the selected logistic '
              'predictions exactly and verifies that final prediction and outcome hashes are unchanged. '
              'Three cached/live source anchors have cosine similarities above 0.99990. '
              'These checks found no feature-index or head-computation mismatch.', '',
              'Using the full-budget train-only scaler, the RMS of the target mean feature vector '
              'is 0.075 for source dev, 0.380 for MMLU near and 3.498 for GPQA, in per-coordinate '
              'source standard-deviation units. GPQA has 514 of 2,048 coordinates whose mean '
              'lies more than three source standard deviations from the source mean. At 128 labels, '
              'all three score-selected MLPs give every GPQA question a probability above 95%. '
              'This describes a large representation and forecast shift; it does not isolate the '
              'contributions of prompt format, question difficulty and domain. Semantic relatedness '
              'alone did not ensure transfer of this readout.', '',
              'This audit was specified after seeing the result and changed no fitted model or official '
              'score. Its first CPU worker failed to import the runner; adding the mounted code path '
              'resolved initialization, and the retry completed. The frozen experimental code was unchanged.', '',
              '## Protocol and integrity', '',
              'MMLU uses the unchanged author 5-shot CoT prompt, exemplar backoff, greedy generation, '
              '2,048 new-token budget, 4,096 context and `Question:` stop. The author’s returned second-save '
              'score, including seeded random fallback, is retained and replayed exactly. '
              'These are sampled MMLU subset scores, not full MMLU-Pro benchmark scores.', '',
              'GPQA uses the full 198-item Diamond reference CSV and unchanged simple-evals prompt, '
              'option permutations and regex scorer at pinned revision '
              '`652c89d0ca9df547706735883097e9537d40dc47`. The declared sampler is native Qwen '
              'non-thinking user chat, no added system message, greedy generation, 2,048 new tokens '
              'and 8,192 context, with one repeat. It is not a claim of equivalence to published '
              'stochastic or multi-repeat model scores.', '',
              'All 637 question identities are unused in tracked project experiments after exact and '
              'predeclared lexical screening. The full Diamond set was preserved. No target outcomes '
              'changed selection, membership, prompts or grading. Covered-domain freshness leaves nine '
              'questions, so that column is descriptive. MMLU near has 200 physics, 21 biology and '
              '9 computer-science questions; its whole-suite score is physics-heavy. GPQA adds a '
              'benchmark, prompt and difficulty shift to subject transfer.', '',
              f"All {len(result['checks'])} recorded integrity checks passed. "
              'The four local unit tests cover score/NLL selection, error versus ensembling, '
              'suite versus subject error, and source subset identity rules.', '',
              f"Raw examples, answers, features, weights and prediction vectors remain in Modal `{protocol['run']}`. "
              'Only code, configuration, hashes and aggregates are local. This is a fixed-checkpoint '
              'transfer study; checkpoint-ranking validation is a separate experiment.', '',
              'Reproduce the frozen pipeline with `modal run runner.py`; regenerate this document '
              'from the exported aggregates with `python build_report.py`.', '']
    lines += debug_report_lines()
    from alignment_reporting import report_lines
    lines += report_lines(HERE)
    from reader_reporting import report_lines as reader_report_lines
    lines += reader_report_lines(HERE)
    assert all(result['checks'].values())
    (HERE / 'RESULTS.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
