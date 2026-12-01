"""Render aggregate-only results for the registered predictor-protocol experiment."""
import json

REPS = {'aligned_existing': 'Aligned answer suffix', 'fixed_protocol': 'Fixed predictor protocol',
        'trained_protocol': 'Learned readout protocol'}
SUITES = ['gpqa_diamond', 'mmlu_near', 'mmlu_broad', 'mmlu_covered_tiny']


def report_lines(here):
    path = here / 'reader_evaluate.json'
    if not path.exists():
        return []
    r = json.loads(path.read_text())
    assert all(r['checks'].values())
    training = r['reader_training']
    lines = ['', '## Dedicated predictor protocol, learned readout tokens, and domain MoE', '',
        '**Outcome: retain the aligned reader as the reference.** At 2,183 source labels, '
        'logistic primary score MAE is 7.49 pp with the aligned answer suffix, 13.87 with '
        'the fixed dedicated protocol, and 13.02 after learning its four readout tokens. '
        'GPQA’s actual score is 28.28%; those three forecasts are 38.01%, 1.01%, and 3.00%. '
        'The dedicated wrapper changes the error from overestimation to severe underestimation. '
        'Learning improves its matched logistic control by 0.86 pp '
        '(paired 95% interval −1.76 to −0.21), within the tentative 0–2 pp prediction, '
        'but the wrapper itself adds a much larger transfer error. MMLU-broad AE also '
        'increases 1.37 pp when training the tokens, above the registered 1-pp materiality threshold.', '',
        '**The useful MoE comparison is on the original aligned representation.** Its primary '
        'MAE is 5.81 pp versus logistic 7.49 and MLP 7.41. GPQA AE falls from 9.73 to 8.26 pp, '
        'MMLU-near from 5.26 to 3.36, and MMLU-broad from 15.15 to 9.57. The primary '
        'MoE-minus-logistic interval is [−1.87, +0.23] pp; MMLU-near’s upper error-difference '
        'bound is +1.94 pp, so the observed improvements do not establish the registered '
        '1-pp noninferiority claim. Covered-nine AE increases 1.17 pp. This is a candidate '
        'for prospective confirmation, not a new best-method confirmation.', '',
        'Uniform experts on the aligned representation have primary MAE 5.27 pp and GPQA AE '
        '1.82 pp, but MMLU-near AE rises to 8.73 pp. Learned routing therefore does not '
        'beat equal weighting on the primary average; it has a different MMLU tradeoff. '
        'The earlier frozen NLL-selected aligned logistic control remains at 4.17 pp '
        'primary MAE (see the preceding repair section). The new MoE result does not supersede '
        'that historical target result or justify reselecting a configuration on these queries.', '',
        '**Source gains and transfer gains separate.** Joint token/head training lowers '
        'source-dev subject-score MAE from 3.65 to 2.20 pp, yet the selected joint readout '
        'has target primary MAE 13.51 pp. Refitting matched heads on learned representations '
        'gives logistic 13.02, MLP 17.65 and MoE 8.07 pp. MoE improves greatly over its '
        'fixed-protocol control (30.72 pp), but remains worse than aligned MoE (5.81 pp). '
        'A clear prediction instruction and source-only learning therefore do not, in this '
        'configuration, deliver the intended score-transfer stability.', '',
        'Training variability is material: learned-protocol MLP predicts GPQA at 41.63%, '
        '2.49%, and 51.88% across the three runs. Their mean prediction of 32.00% looks close '
        'to 28.28%, while their mean absolute error is 20.91 pp. Fixed-protocol MoE predictions '
        'are 43.53%, 91.55%, and 95.57%. Report per-run errors rather than interpreting an '
        'unregistered average of predictions as a stable model.', '',
        'At 128 labels, source-dev selects epoch zero: learned and fixed features are identical. '
        'Dedicated-protocol logistic improves the primary average from 13.54 to 6.43 pp, '
        'but MMLU-broad AE increases from 13.06 to 37.03 pp. Aligned MoE gives primary MAE '
        '12.83 pp versus the source-rate control’s 9.70. Neither budget establishes a '
        'general replacement for the aligned reader under the MMLU safeguard.', '',
        '**Belief update and next discriminating question.** The fixed-wrapper result weakens '
        'the hypothesis that a dedicated instruction alone stabilizes cross-benchmark forecasts. '
        'The matched trained-token comparison supports a smaller, configuration-dependent '
        'learning benefit. This wrapper jointly changes instruction, policy serialization and '
        'readout location, so it does not isolate which component causes the transfer shift. '
        'Retain aligned features; treat aligned MoE as a regression-supported candidate. '
        'A future token study should isolate suffix learning from prefix rewriting before '
        'another architecture or learning-rate search. No further experiment was launched.', '',
        'This registered follow-up compares a dedicated prediction instruction with the aligned '
        'answer-prefix representation. The complete official solver input, including any answer '
        'prefix, is quoted inside `<solver_input>`; actual answering conditions are in '
        '`<solver_policy>`. Prediction is read after a separate `<success_prediction>` marker '
        'and four virtual tokens. The solver, vocabulary embeddings, official answers and scores '
        'are unchanged. All 637 evaluation questions had been inspected in earlier experiments; '
        'this is regression evidence, not a new prospective confirmation.', '',
        'The fixed and trained protocol controls start from the same four embeddings for each seed. '
        'Only 8,192 soft-token parameters and a 2,052-parameter linear head are updated during '
        'reader training. Both budgets reuse the original source train/dev identities. '
        'Reader learning rate and epoch, then each downstream head, are selected using source-dev '
        'mean subject-score absolute error averaged across three seeds. Query labels are excluded '
        'from training and selection. Epoch zero is an eligible reader checkpoint.', '',
        'This learned suffix is closely related to the frozen-backbone variant in '
        '[IntroLM §4.1](https://aclanthology.org/2026.findings-acl.598.pdf), rather than a new '
        'special-token mechanism. Our explicit prediction wrapper changes the textual prefix, '
        'so these runs use an auxiliary predictor prefill; they do not reuse the official '
        'solver’s generation cache.', '',
        'Domain MoE fits three outcome experts on the source math/chemistry/engineering groups '
        'and a source-domain gate on hidden states. Query subject names are not routing inputs. '
        'Uniform experts use the same expert family with equal weights and their own source-dev '
        'regularization choice. Their contrast measures the complete selected routing procedure; '
        'it does not hold the selected expert regularization fixed.', '',
        '### Score estimates and errors', '',
        'Estimates and absolute errors below average the three individual runs. Primary MAE is '
        'the equal-weight mean of MMLU-near and GPQA whole-suite absolute errors, computed per run '
        'before averaging. The covered MMLU subset has nine questions and is descriptive.', '']
    for budget, methods in r['summaries'].items():
        lines += [f'#### Source outcome budget: {budget}', '',
                  '| Representation / head | GPQA estimate / AE | MMLU-near estimate / AE | MMLU-broad estimate / AE | Covered estimate / AE | Primary MAE |',
                  '|---|---:|---:|---:|---:|---:|']
        for name, row in methods.items():
            values = [f"{100*row['suites'][s]['predicted']:.2f}% / {row['suites'][s]['score_error_pp']:.2f}" for s in SUITES]
            lines.append(f"| {name} | " + ' | '.join(values) + f" | {row['primary_mae_pp']:.2f} |")
        first = next(iter(methods.values()))
        lines += ['', 'Actual scores: ' + '; '.join(f"{s} {100*first['suites'][s]['actual']:.2f}%" for s in SUITES) + '.', '']
    lines += ['### Reader selection and training process', '',
              '| Budget | Train / dev labels | Initial head C reference | Selected token LR / epoch | Dev subject MAE before → selected | Token RMS displacement, each seed | Time (s) |',
              '|---|---:|---:|---:|---:|---|---:|']
    for budget, b in training['budgets'].items():
        choice = b['selection']; initial = b['initial_head_selection']
        lines.append(f"| {budget} | {b['source_train_n']} / {b['source_dev_n']} | {initial['c']:g} | {choice['lr']:g} / {choice['epoch']} | "
                     f"{initial['dev_subject_mae_pp']:.3f} → {choice['dev_subject_mae_pp']:.3f} | " +
                     ', '.join(f'{v:.5f}' for v in b['token_displacement_rms']) + f" | {b['seconds']:.1f} |")
    lines += ['', 'Training curves below report online minibatch BCE and token-gradient norms for '
              'the six members in order: LR .001 seeds 467/468/469, then LR .01 seeds 467/468/469. '
              'Online training BCE is not a fixed-checkpoint train/dev gap.', '',
              '| Budget | Epoch | Online training BCE, six members | Mean token gradient norm, six members | Time (s) |',
              '|---|---:|---|---|---:|']
    for budget, b in training['budgets'].items():
        for h in b['history']:
            lines.append(f"| {budget} | {h['epoch']} | " + ', '.join(f'{v:.4f}' for v in h['online_train_bce']) + ' | ' +
                         ', '.join(f'{v:.4f}' for v in h['mean_token_gradient']) + f" | {h['seconds']:.1f} |")
    lines += ['', '| Budget | Token LR | Epoch | Source-dev subject MAE | Source-dev NLL |', '|---|---:|---:|---:|---:|']
    for budget, b in training['budgets'].items():
        for c in b['candidates']:
            lines.append(f"| {budget} | {c['lr']:g} | {c['epoch']} | {c['dev_subject_mae_pp']:.4f} | {c['dev_nll']:.5f} |")
    lines += ['', '### Paired comparisons', '',
              'Negative error differences favor the first method. Intervals use 2,000 paired '
              'question resamples, conditional on the source data and fitted predictors. '
              'They do not include uncertainty from collecting a different source training set.', '',
              '| Budget | First minus second | Primary AE difference [95% interval] | GPQA AE difference | MMLU-near AE difference | MMLU-broad AE difference |',
              '|---|---|---:|---:|---:|---:|']
    for budget, comparisons in r['contrasts'].items():
        for name, c in comparisons.items():
            p = c['primary']; lo, hi = p['ci95']; d = c['suite_error_deltas']
            lines.append(f"| {budget} | {name.replace('__minus__', ' − ')} | {p['delta_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                         f"{d['gpqa_diamond']:+.3f} | {d['mmlu_near']:+.3f} | {d['mmlu_broad']:+.3f} |")
    lines += ['', '### All seeds and secondary diagnostics', '',
              '| Budget | Representation / head | Seed | Suite | Predicted score (%) | AE (pp) | Subject MAE (pp) | NLL | Brier | AUROC |',
              '|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for name, suite_rows in r['all_metrics'].items():
        parts = name.split('__'); budget = parts[0]
        method = '/'.join(parts[1:-1]) if len(parts) == 4 else parts[1]
        seed = parts[-1].removeprefix('s') if len(parts) == 4 else 'fixed'
        for suite, m in suite_rows.items():
            lines.append(f"| {budget} | {method} | {seed} | {suite} | {100*m['predicted']:.3f} | {m['score_error_pp']:.3f} | "
                         f"{m['subject_mae_pp']:.3f} | {m['nll']:.5f} | {m['brier']:.5f} | {m['auroc']:.4f} |")
    lines += ['', '### Selected heads and routing diagnostics', '',
              'All selected head settings and source-dev scores:', '', '```json',
              json.dumps(r['head_selection'], indent=2), '```', '',
              'Mean gate weights and expert forecasts are retained for every run and suite in '
              '`reader_evaluate.json` under `head_diagnostics`. Full candidate grids and fit times '
              'are in `reader_heads.json`; these aggregates contain no raw examples.', '',
              '### Integrity, cost, and reproduction', '',
              f"All {len(r['checks'])} recorded checks passed, including unchanged official outcomes, "
              'source arrays, original result files and aligned query features; exact reuse of '
              'the aligned logistic/MLP predictions; and source-only fitting. The cached-prefix '
              'implementation was checked against a full forward pass and backpropagation into '
              'the soft tokens, while all backbone parameters remained frozen.', '',
              f"Reader validation: `{json.dumps(training['validation'], sort_keys=True)}`.", '',
              f"Reader extraction/training: {r['cost']['reader_seconds']:.1f} s; head fitting: "
              f"{r['cost']['head_seconds']:.1f} s, sequential stages on one A100-80GB. "
              'These are measured successful-stage durations, excluding cold starts and the '
              'failed timing-record attempt, not a deployment speedup estimate. '
              'No new solver answers were generated. The predictor adds a textual wrapper and '
              'four virtual tokens to prefill; its training label budget includes source development labels.', '',
              'The first head-stage attempt stopped before target scoring because its duration '
              'field referenced `begin` instead of `beginning`. `reader_resume.py` applies exactly '
              'that timing-only correction, archives both original and executed source plus their '
              'hashes in remote `implementation_amendment`, and reuses the completed reader '
              'training. The original registered files remain unchanged.', '',
              'Reproduce preparation and reader training with `modal run reader_experiment.py '
              '--stage prepare` and `modal run reader_experiment.py --stage readers`, then '
              'run the corrected head/evaluation stages with `modal run reader_resume.py`. '
              'Regenerate this report with `python build_report.py`. '
              'Raw prompts, arrays and weights remain under the parent '
              'Modal run’s `predictor_protocol` directory. The registered design is '
              '`reader_protocol.json`; code and dependency hashes are recorded in remote '
              '`registration.json`.', '']
    return lines
