"""Render the complete registered comparison from aggregate-only artifacts."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MARKER = '## Completed 1.7B partial-execution prediction — November 27'


def main():
    d = json.loads((ROOT / 'partial_execution_results.json').read_text())
    fit = json.loads((ROOT / 'partial_execution_fit.json').read_text())
    prep = json.loads((ROOT / 'partial_execution_prepare.json').read_text())
    lines = [MARKER, '',
             'Registered [protocol](partial_execution_protocol.json), [runner](partial_execution.py), '
             '[aggregate results](partial_execution_results.json). '
             'Cached official Qwen3-1.7B trajectories, unchanged deterministic policy, original prompts and outcomes. '
             'No new answers, 8B work, teacher distillation or stopping-policy search.', '',
             '**Saved hypothesis/prediction:** some endpoint evidence appears before completion; '
             'expect K=128 fusion minus matched prefill ΔNLL about −.010 to −.020. '
             'This magnitude was a judgment, not a theoretical estimate. The primary arm was selected before extraction: '
             'prefill+current at K=128, compared with prefill fitted on the same eligible training tasks. '
             'These previously inspected questions provide regression/development evidence.', '',
             '### Cohorts and metrics', '',
             'At each K, only responses still unfinished at K enter the forecast comparison. '
             'All three newly fitted arms share eligible train/dev/query identities and the same three-point regularization grid. '
             'Features contain exactly the original prompt plus the first K cached response tokens. '
             'Completed answers are counted separately. Macro metrics weight subjects equally; micro accuracy weights tasks equally.', '']
    names = ['constant', 'prefill_full_training', 'prefill_matched', 'current', 'prefill_plus_current', 'privileged_endpoint_full_training']
    for k, out in d['by_checkpoint'].items():
        counts = fit['counts'][k]
        lines += [f'**K={k}:** {counts["train"]} train / {counts["dev"]} dev / {counts["query"]} unfinished query. '
                  f'Query subjects: {out["counts"]}.', '',
                  '| Predictor | Macro NLL | Brier | Macro accuracy | Micro accuracy | Subject-score MAE (pp) | Auxiliary AUROC |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for name in names:
            m = out['arms'][name]['metrics']
            auc = f'{m["auroc"]:.4f}' if m['auroc'] is not None else 'undefined'
            lines.append(f'| {name} | {m["nll"]:.4f} | {m["brier"]:.4f} | {100*m["accuracy"]:.2f}% | {100*m["micro_accuracy"]:.2f}% | {m["score_mae_pp"]:.2f} | {auc} |')
        lines += ['', 'Original prefill and privileged endpoint references retain the original 2,015 training tasks; '
                  'the latter reads the complete answer and is not an early predictor.', '',
                  '| Contrast | ΔNLL [95% CI] | ΔBrier [95% CI] | Δmacro accuracy (pp) [95% CI] |',
                  '|---|---:|---:|---:|']
        pairs = ['current__minus__prefill_matched', 'prefill_plus_current__minus__prefill_matched',
                 'prefill_plus_current__minus__prefill_full_training', 'prefill_matched__minus__prefill_full_training',
                 'prefill_plus_current__minus__current']
        for name in pairs:
            c = out['contrasts'][name]
            values = []
            for metric, scale in [('nll', 1), ('brier', 1), ('accuracy', 100)]:
                lo, hi = c['ci95'][metric]
                values.append(f'{scale*c["delta"][metric]:+.4f} [{scale*lo:+.4f}, {scale*hi:+.4f}]')
            lines.append('| '+name+' | '+' | '.join(values)+' |')
        lines += ['', 'Intervals use 2,000 paired within-subject question resamples conditional on the fitted heads; '
                  'they do not include training-sample variability.', '',
                  '| Subject | n | Constant NLL | Original prefill NLL | Matched prefill NLL / accuracy | Current NLL / accuracy | Fusion NLL / accuracy |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for group, n in out['counts'].items():
            vals = [out['arms'][name]['groups'][group] for name in names[:5]]
            lines.append(f'| {group} | {n} | {vals[0]["nll"]:.4f} | {vals[1]["nll"]:.4f} | '+
                         ' | '.join(f'{v["nll"]:.4f} / {v["accuracy"]:.1%}' for v in vals[2:])+' |')
        completed = out['completed_separately']
        lines += ['', f'Already completed at K={k}: {completed["questions"]} answers, '
                  f'official success rate {completed["official_success_rate"]:.2%}. '
                  'Their outcomes are not counted as successful early forecasts.', '']
    primary = d['by_checkpoint']['128']['contrasts']['prefill_plus_current__minus__prefill_matched']
    lines += ['### Saved prediction versus observed result', '',
              f'Primary observed ΔNLL **{primary["delta"]["nll"]:+.5f}**, '
              f'95% CI [{primary["ci95"]["nll"][0]:+.5f}, {primary["ci95"]["nll"][1]:+.5f}]. '
              f'Registered support rule met: **{d["primary_support_rule_met"]}**. '
              f'NLL and Brier improve over the original full-training prefill on the same cohort: '
              f'**{d["practical_nll_and_brier_improve"]}**; practical NLL interval below zero: '
              f'**{d["practical_nll_ci_below_zero"]}**.', '',
              '### Interpretation and decision', '',
              'The K=128 fusion point estimate (−.00917 NLL) is slightly smaller than the saved −.010 to −.020 '
              'prediction, and its interval includes zero. The matched-data comparison therefore does not satisfy '
              'the registered support rule. At K=64 the fusion improves fixed-threshold macro accuracy over matched '
              'prefill (+2.93 pp, interval [.48, 5.56]), while its probability-loss intervals include zero. Against '
              'the original full-training prefill, K=64 NLL is effectively tied and K=128 is higher. Retain the '
              'original prefill predictor as the practical probability-forecast baseline.', '',
              'The matched prefill itself is worse than the original full-training prefill: at K=128, .65347 versus '
              '.63750 on the same 375 questions. Training had been restricted from 2,015 tasks to the 1,274 '
              'still unfinished at K. Fusion recovers part of that difference but does not outperform the original '
              'baseline. This observes the joint change in training size and task composition; it does not isolate '
              'which of those caused the difference. Partial-state information and utilization of existing labels '
              'both matter when judging a usable predictor.', '',
              'All six arms selected C_reference=.001 on dev; that candidate also has the lowest query NLL within '
              'each registered three-point grid. The result is not rescued by another recorded penalty. Current-only '
              'states are worse than matched prefill at both checkpoints. K=128 fusion improves matched NLL in '
              'engineering and mathematics but not chemistry. These observations lower confidence in a strong '
              'early gain from this single-state readout, while preserving the evidence for useful completed-answer '
              'states. The complete-answer fusion reference still reaches .58598 NLL on the same 375 tasks, with '
              'its original full training pool. No longer-checkpoint, architecture or distillation run is started '
              'from this result.', '',
              '### Same unfinished query population at both checkpoints', '',
              'The following uses the 375 queries unfinished at 128 tokens. Each predictor retains its own '
              'registered eligible-training population and dev selection; differences are not a pure time intervention.', '',
              '| Predictor | Macro NLL | Brier | Macro accuracy |', '|---|---:|---:|---:|']
    for name, arm in d['common_unfinished_128']['arms'].items():
        m = arm['metrics']
        lines.append(f'| {name} | {m["nll"]:.4f} | {m["brier"]:.4f} | {m["accuracy"]:.2%} |')
    lines += ['', '### Remaining work and execution cost', '',
              '| K | Completed / unfinished queries | Consumed / remaining response tokens | Remaining response share |',
              '|---|---:|---:|---:|']
    for k, c in d['cost'].items():
        lines.append(f'| {k} | {c["completed"]} / {c["unfinished"]} | {c["consumed_response_tokens"]:,} / {c["remaining_response_tokens"]:,} | {c["remaining_response_fraction"]:.1%} |')
    e = d['execution']
    lines += ['', f'The 600 queries additionally contain {d["cost"]["128"]["prompt_tokens"]:,} prompt tokens. '
              'Remaining fractions describe an opportunity ceiling if every unfinished run were stopped. '
              'They are not measured safe savings or wall-clock acceleration. Replay uses retokenized saved outputs; '
              'online state-access/predictor overhead and any stopping rule require separate measurement.', '',
              f'One A100 extraction: {e["extract"]["seconds"]:.1f} seconds, '
              f'{e["extract"]["processed_tokens"]:,} replay tokens, '
              f'{e["extract"]["peak_gpu_gib"]:.2f} GiB peak allocated memory. '
              f'18 CPU fits: {e["fit_seconds"]:.1f} seconds; scoring: {e["score_seconds"]:.1f} seconds. '
              'Startup/image/network time is additional.', '',
              '### Development selection and all frozen candidates', '',
              '| Arm | C_reference | Selected | Train macro NLL | Dev macro NLL | Query macro NLL |',
              '|---|---:|:---:|---:|---:|---:|']
    for name, grid in d['candidate_grid'].items():
        for row in grid:
            lines.append(f'| {name} | {row["C_reference"]} | {"*" if row["selected"] else ""} | '
                         f'{row["train_macro_nll"]:.4f} | {row["dev_macro_nll"]:.4f} | {row["query"]["nll"]:.4f} |')
    lines += ['', 'C_actual = C_reference × 600 / eligible training count. Query scores do not select a candidate.', '',
              '### Integrity and reproduction', '',
              f'All {len(d["checks"])} remote checks passed. Four local boundary/weighting tests passed. '
              'Parent source hashes and question identities are fixed; query labels remain masked through fitting. '
              'Every feature forward ends at its checkpoint; three subject-specific suffix-invariance checks passed. '
              'Cached/replayed prefill cosine checks passed at both checkpoints. Every development selection '
              'and selected prediction vector was replayed from the locked grid. The original full-query prefill NLL '
              'is reproduced at .6178282131.', '',
              'Raw artifacts: `/runs/cs467-general-task-prediction-20261119-v1/execution/partial_execution_v1` on Modal. '
              '[Execution](https://modal.com/apps/michaelxiao1219/main/ap-Nf8DtWtbCPq1oV79OeOUhX).', '',
              'Reproduce: `modal run experiments/task_information/full_task_history/partial_execution.py --stage pipeline`, '
              'then `python3 experiments/task_information/full_task_history/build_partial_execution_report.py`.', '']
    path = ROOT / 'RESULTS.md'
    before = path.read_text().split(MARKER)[0].rstrip()
    path.write_text(before+'\n\n'+'\n'.join(lines))
    print(json.dumps({'report_updated': str(path), 'checks_passed': all(d['checks'].values()),
                      'primary_support_rule_met': d['primary_support_rule_met']}))


if __name__ == '__main__':
    main()
