"""Aggregate report and independent arithmetic checks for code evaluation."""
from pathlib import Path
import json,hashlib,math

HERE=Path(__file__).resolve().parent


def main():
    r=json.loads((HERE/'evaluate.json').read_text());p=json.loads((HERE/'protocol.json').read_text())
    prepared=json.loads((HERE/'prepare.json').read_text());fit=json.loads((HERE/'fit_code.json').read_text())
    assert all(r['checks'].values())
    for remote,digest in prepared['code_sha256'].items():
        local=HERE.parent/Path(remote).relative_to('/root/score_confirmation')
        assert hashlib.sha256(local.read_bytes()).hexdigest()==digest,local
    for name,suites in r['all_metrics'].items():
        for s,v in suites.items():
            assert math.isclose(v['score_error_pp'],100*abs(v['predicted']-v['actual']),abs_tol=1e-10)
            assert v['actual']==r['query_scores'][s]['score']
    for name,v in r['code_labels'].items():
        assert math.isclose(v['primary_mae_pp'],sum(m['score_error_pp'] for m in v['suites'].values())/2,abs_tol=1e-10)
    for budget,methods in r['source_only'].items():
        for method,v in methods.items():
            prefix=f'{budget}__{method}'
            mm=[x for k,x in r['all_metrics'].items() if k==prefix or k.startswith(prefix+'__')]
            assert len(mm)==(1 if method.startswith('source_') else 3)
            expected=sum(m[s]['score_error_pp'] for m in mm for s in ['cruxeval_output','mbpp_plus'])/(2*len(mm))
            assert math.isclose(expected,v['primary_mae_pp'],abs_tol=1e-10)
    suites=['cruxeval_output','mbpp_plus'];cost=r['cost']
    out=['# Non-agentic code capability prediction','',
         'Frozen Qwen3-1.7B, November30,2026. Two success mechanisms are evaluated: '
         'predicting a short program’s output, and generating a function that passes '
         'the original MBPP+ tests. Agentic work is deferred.', '',
         '**Main finding:** with the identical256 code-label budget, a single pooled '
         'logistic head has6.04pp primary score MAE, separate benchmark heads6.57, '
         'and a two-expert MoE6.53. Learned routing selects the appropriate suite '
         'expert on every audited input and assigns it about99.7% mean weight. '
         'The MoE therefore closely reproduces separate heads rather than adding '
         'a large gain. The per-suite support-rate estimate is more accurate for '
         'the primary score objective, at3.73pp.', '',
         '**Prediction update:** knowledge-only transfer loses calibration as expected: '
         'full-budget LR-score/LR-NLL primary MAE9.38/16.23 and MoE-score/MoE-NLL '
         '8.80/15.16, versus source-rate6.81. Thus source NLL selection is not '
         'universally better under a larger mechanism/policy shift. Code-supervised '
         'separate heads improve by9.65pp relative to the previously strongest '
         'knowledge LR-NLL, and the1-pp-or-smaller predicted MoE/separate gap is '
         'borne out (−0.042pp). The pooled head improves by0.53pp over separate '
         'heads on this fixed support. Its remaining score bias, especially on '
         'MBPP+, is the relevant downstream limitation.', '',
         'The code-trained pooled head has query AUROC .749/.665 on CRUXEval/MBPP+, '
         'versus .619/.493 for knowledge LR-NLL. Its probability estimates now '
         'discriminate outcomes, while score MAE2.56/9.53 still exceeds the '
         'support-rate errors .78/6.69. This separates useful item-level signal '
         'from reliable aggregate calibration; it motivates estimator/calibration '
         'work before further architecture complexity. No additional sweep is run.', '',
         '## Official scores and prediction populations','',
         '| Benchmark | Full correct / total | Full official score | Query correct / total | Query score |',
         '|---|---:|---:|---:|---:|']
    for s in suites:
        a=r['official_scores'][s];b=r['query_scores'][s]
        out.append(f"| {s} | {a['correct']} / {a['n']} | {100*a['score']:.3f}% | {b['correct']} / {b['n']} | {100*b['score']:.3f}% |")
    out += ['',
        'All1178 original tasks were generated and scored with their fixed author '
        'protocols. Before features or outcomes, each benchmark was assigned96 '
        'training and32 development items; the remaining672 CRUXEval and250 MBPP+ '
        'items form the prediction queries. There were no exact or registered '
        'high-lexical matches to tracked historical tasks. Full official scores '
        'and held-out predictor errors use different populations and are kept explicit.', '',
        '## Zero code labels: frozen knowledge-trained predictors','',
        'These predictors use prior math/chemistry/engineering outcomes:128=96+32 '
        'or2183=2015+168 source labels. All64 previous vectors were replayed, and '
        'new source-only forecasts were locked before generation. All original '
        'MLP fits are retained; reported errors average fits, not their forecasts. '
        'Cells show mean predicted percent / mean AE in percentage points.', '']
    for budget,methods in r['source_only'].items():
        out += [f'Budget: {budget} source labels.','',
                '| Method | CRUXEval predicted / AE | MBPP+ predicted / AE | Primary MAE |',
                '|---|---:|---:|---:|']
        for name,v in methods.items():
            cells=[f"{100*v['suites'][s]['predicted']:.3f}% / {v['suites'][s]['score_error_pp']:.3f}" for s in suites]
            out.append(f'| {name} | '+' | '.join(cells)+f" | {v['primary_mae_pp']:.3f} |")
        out.append('')
    out += ['## Same code labels: independent heads or shared model?','',
        'All methods have the identical256 code outcomes:128 per benchmark. '
        'The train-only scaler is shared and fitted on192 training vectors. '
        'Regularization is selected using64 source-dev outcomes and NLL; the '
        'remaining922 labels are not read for fitting or selection.', '',
        'Separate logistic dispatches to the head for the known benchmark. '
        'Pooled logistic uses one head. MoE fits two per-suite logistic experts '
        'and a feature-only gate, jointly selecting the expert/gate penalties '
        'using equal-suite dev NLL. The same-expert uniform control changes '
        'only the routing of those selected expert weights. Domain supervision '
        'is source suite identity; target suite identity is not fed into the gate.', '',
        '| Method | CRUXEval predicted / AE | MBPP+ predicted / AE | Primary MAE |',
        '|---|---:|---:|---:|']
    for name,v in r['code_labels'].items():
        cells=[f"{100*v['suites'][s]['predicted']:.3f}% / {v['suites'][s]['score_error_pp']:.3f}" for s in suites]
        out.append(f'| {name} | '+' | '.join(cells)+f" | {v['primary_mae_pp']:.3f} |")
    out += ['',
        'Primary MAE is the equal-suite mean of whole-query score errors. '
        'The knowledge-only and code-label arms have different supervision '
        'budgets; only the latter architecture-sharing comparison matches all '
        'code labels. Code fitting is deterministic with one fixed support split.', '',
        '### Source-dev choices and diagnostics','', '```json',json.dumps(r['choices'],indent=2),'```','',
        'Gate diagnostics (mean weights and routing accuracy; predictions do not '
        'use the query labels):','', '```json',json.dumps(r['routing'],indent=2),'```','',
        'Train/dev probability and score metrics for all code arms are retained '
        'in `fit_code.json`; individual fit/query suite metrics, secondary full-suite '
        'source-only forecasts, NLL/Brier/AUROC are retained in `evaluate.json`.', '',
        '## Paired differences','',
        '2,000 paired question resamples within suite, conditional on the '
        'fixed support and fitted models. Every CRUX code family is unique in '
        'this audited population. Negative favors the first method. Intervals '
        'do not include variability across alternative source support draws.', '',
        '| Contrast | Unit | AE difference | 95% interval |','|---|---|---:|---:|']
    for name,c in r['comparisons'].items():
        for unit,v in {'primary':c['primary'],**c['suites']}.items():
            out.append(f"| {name} | {unit} | {v['delta_pp']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] |")
    out += ['','## Prediction versus observation','',
        'Saved transfer prediction: '+p['prediction']['transfer'],'',
        'Saved adaptation prediction: '+p['prediction']['adaptation'],'',
        'Saved sharing prediction: '+p['prediction']['sharing'],'',
        'Measured contrast summary:','', '```json',json.dumps(r['conclusion'],indent=2),'```','',
        '## Direct target sampling and costs','',
        'Direct sampling purchases target-query outcomes in addition to any '
        'source labels; this comparator uses5000 uniform draws without replacement.', '',
        '| Suite | Target labels | MAE (pp) | RMSE (pp) |','|---|---:|---:|---:|']
    for s,bb in r['direct_target_sampling'].items():
        for b,v in bb.items():out.append(f"| {s} | {b} | {v['mae_pp']:.3f} | {v['rmse_pp']:.3f} |")
    grading_cost=(f"{cost['grade_seconds']:.2f}s" if cost['grade_seconds'] is not None else
                  'not recorded: the post-grading schema exception interrupted the timer')
    out += ['',
        f"Feature extraction stage {cost['extract']['seconds']:.2f}s, frozen prediction/replay "
        f"{cost['source_prediction_seconds']:.2f}s, generation {cost['generate']['seconds']:.2f}s, "
        f"official grading {grading_cost}, new head fitting/prediction "
        f"{cost['fit_code_seconds']:.2f}s. Extraction includes model startup; generation "
        'timers exclude startup. These component measurements do not constitute '
        'a matched end-to-end deployment speed ratio. The256 code support labels '
        'and historical knowledge labels remain offline acquisition costs.', '',
        '## Official implementations and integrity','',
        '[CRUXEval](https://github.com/facebookresearch/cruxeval/tree/190faf16d175b5847b0af05d937872b1fb395942): '
        'unchanged direct output prompt, total context+generation cap2048, '
        'greedy one sample, original stop/parser and3sec execution scorer. '
        '[EvalPlus0.3.1](https://github.com/evalplus/evalplus/tree/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2): '
        'MBPP+v0.2.0, original instruction/assistant prefix,768 new tokens, '
        'greedy, Qwen non-thinking chat, original stop/sanitize and full base+plus '
        'tests. Dataset/code revisions and hashes were fixed before outcomes.', '',
        'The reader retains complete task content and assistant prefix using '
        'the previously established aligned suffix; native solver controls '
        'are kept in the solver input. Actual per-item generation budgets '
        'enter the existing policy covariates. This tests the existing frozen '
        'predictor outside its knowledge-source policy conditions.', '',
        f"All{len(r['checks'])} recorded final checks pass. Code/model/data hashes, "
        'source anchors, full prompt/token matching, old64-vector replay, '
        'pre-generation source forecast lock and support-only adaptation '
        'are checked. Program execution exposes only the new work volume. '
        'No post-outcome task removal, prompt change or regrading is used.', '',
        'Preparation issues before registration are retained in '
        '`preparation_issues.json`. The post-grading EvalPlus0.3.1 aggregation '
        'schema correction is recorded in `implementation_amendment.json` and '
        '`resume_code.py`; all original scores are retained and neither grader '
        'is rerun. Frozen code snapshots, raw tasks, '
        'programs, features, labels and model files remain on Modal volume '
        f"`{p['volume']}` at `{p['run']}`. The original stages are in `run_code.py`; "
        'finish their retained grading results with `modal run resume_code.py`. '
        'render this aggregate-only report with `python report.py`.', '']
    (HERE/'RESULTS.md').write_text('\n'.join(out))
    print(json.dumps(dict(status='verified',metric_rows=sum(map(len,r['all_metrics'].values())),
                         code_models=len(r['code_labels']),source_vectors=64,checks=len(r['checks']))))


if __name__=='__main__':main()
