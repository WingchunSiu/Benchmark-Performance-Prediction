"""Report the complete aggregate matrix without downloading raw task data."""
import json
import hashlib
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    r=json.loads((HERE/'evaluate.json').read_text());p=json.loads((HERE/'protocol.json').read_text())
    registration=json.loads((HERE/'prepare.json').read_text());selection=json.loads((HERE/'select.json').read_text())
    lock=json.loads((HERE/'predict.json').read_text())
    assert all(r['checks'].values()) and all(selection['checks'].values())
    for filename,digest in registration['code_sha256'].items():
        path=HERE.parent/Path(filename).relative_to('/root/score_confirmation')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,path
    for tag,data in r['sets'].items():
        assert len(data['all_metrics'])==64
        primary=p['query_sets'][tag]['primary']
        for budget,methods in data['summaries'].items():
            for method,summary in methods.items():
                prefix=f'{budget}__{method}'
                fits=[v for k,v in data['all_metrics'].items() if k==prefix or k.startswith(prefix+'__')]
                assert len(fits)==(1 if method.startswith('source_') else 3)
                value=sum(sum(v[s]['score_error_pp'] for s in primary)/len(primary) for v in fits)/len(fits)
                assert math.isclose(value,summary['primary_mae_pp'],abs_tol=1e-10)
                for fit in fits:
                    for s,v in fit.items():
                        assert math.isclose(100*abs(v['predicted']-v['actual']),v['score_error_pp'],abs_tol=1e-10)
                        assert math.isclose(v['actual'],data['official_scores'][s]['score'])
    rows=['# Matched source-dev NLL selection: logistic and domain MoE','',
          'Qwen3-1.7B, November 30, 2026. The core objective is source-outcome-based, '
          'inference-efficient capability estimation on related task sets. This CPU-only '
          'control reuses frozen aligned features and previously trained candidate weights. '
          'No source/query labels, weights, solver prompts or official scores are changed.', '',
          '**Evidence scope:** both target sets have already been inspected. This is a '
          'query-informed mechanism control, not a new independent confirmation. '
          'All choices use source dev only, with equal-subject NLL for every method. '
          'The downstream metric remains score MAE.', '',
          '## Main comparison','',
          '| Target batch | Source labels | Logistic, score choice | Logistic, NLL choice | MoE, score choice | MoE, NLL choice |',
          '|---|---:|---:|---:|---:|---:|']
    for tag,data in r['sets'].items():
        for budget,methods in data['summaries'].items():
            v=[methods[k]['primary_mae_pp'] for k in ['logistic_score','logistic_nll','domain_moe','domain_moe_nll']]
            rows.append(f'| {tag} | {budget} | '+' | '.join(f'{x:.3f}' for x in v)+' |')
    rows += ['',
        'All values are percentage points. Each primary is the equal-weight average of '
        'GPQA and its batch-specific MMLU-near whole-subset score errors. The old near '
        'set has physics/biology/computer science; the later near set is44 physics '
        'questions. These units are reported separately, and errors are averaged '
        'over fits rather than averaging their predictions.', '',
        '## Saved predictions and interpretation','',
        p['prediction']['primary'],'',p['prediction']['small_budget'],'',p['prediction']['routing'],'',
        '**Observed versus predicted:** on fresh396, full-budget MoE primary MAE falls '
        'from6.168 to2.977 pp (−3.191; conditional95% interval[−4.382,+1.271]). The '
        'direction matches the prediction and the point reduction is slightly larger '
        'than the rough1–3pp working range. All three fresh subsets improve versus '
        'MoE-score: GPQA8.462→5.703, physics3.873→0.252, broad2.601→0.611. The remaining '
        'gap to logistic-NLL is1.955 pp on the primary; MoE is more accurate on physics '
        'and broad, while GPQA accounts for its aggregate disadvantage.', '',
        'On old637, full-budget primary MAE is5.808→5.772, essentially unchanged. '
        'GPQA improves8.259→4.964, but near MMLU worsens3.357→6.580 and broad worsens '
        '9.568→13.180. The negligible old-batch improvement gives little evidence '
        'for a broadly transferable selection gain. Source-dev selection '
        'moves predictions in different directions that help different target mixtures.', '',
        'The128-label forecast also matches in direction: fresh396 primary11.187→7.504 '
        'and GPQA18.868→10.564. Old637 primary12.833→7.049. Compared with matched '
        'logistic-NLL, MoE is slightly better on old637 (7.049 versus7.592) and worse '
        'on fresh396 (7.504 versus5.418). Report these budget and batch interactions; '
        'neither architecture dominates every comparison.', '',
        '**Mechanism update:** full-budget NLL selection chooses expertC_reference=1e-4 '
        'and gateC_reference=.001, instead of1e-5/.1 under score selection. At those '
        'fixed NLL-selected expert weights, equal routing gives primary2.420 versus '
        'learned routing2.977 on fresh396, and5.274 versus5.772 on old637. Learned '
        'routing worsens GPQA but helps MMLU, consistent with the predicted domain '
        'tradeoff. At128 labels the learned gate helps all old637 suites relative '
        'to the same experts, but hurts fresh physics. The current evidence supports '
        'conditional value from specialization, not a universal routing benefit.', '',
        '**Decision:** the symmetric selection comparison is complete. Retain '
        'pooled logistic as the primary reference and keep the measured MoE tradeoffs. '
        'No residual-model fitting or additional grid is launched here. Before that '
        'next comparison, validation must test transfer to withheld domains and '
        'separate data scale from architecture. With only three source subjects, '
        'leave-one-subject-out would be a limited diagnostic rather than a complete '
        'simulation of benchmark shift. The shared-base/residual proposal remains '
        'an untested statistical hypothesis, not an assumed performance gain.', '',
        'Observed decisions (descriptive, conditional on the fixed fits):','',
        '```json',json.dumps(r['conclusion'],indent=2),'```','',
        '## Frozen source selections','',
        '| Labels | Method | Criterion | Expert/logistic C reference | Gate C reference | Dev subject MAE | Dev macro NLL |',
        '|---|---|---|---:|---:|---:|---:|']
    for b,methods in r['source_choices'].items():
        for m,rules in methods.items():
            for rule,v in rules.items():
                rows.append(f"| {b} | {m} | {rule} | {v['c']} | {v.get('gate_c','—')} | {v['subject_mae_pp']:.4f} | {v['macro_nll']:.6f} |")
    rows+=['',
        'Every method uses mean per-question NLL within each source subject, then an '
        'equal average across the three subjects. This fixes the earlier distinction '
        'between stored pooled MoE dev NLL and the logistic macro-NLL selection rule. '
        'Experts and gates were already fitted; only the choice among the fixed old '
        'grid changes. Gate supervision itself remains source-domain classification.', '',
        '## Complete score matrix','',
        'Cells are mean predicted percent / mean per-fit absolute error in pp. '
        'The first10 methods have3 stored fits each; source constants have1. '
        'Logistic and expert procedures are deterministic on the fixed source subsets. '
        'No fit is selected using target results.']
    for tag,data in r['sets'].items():
        suites=list(data['official_scores'])
        rows+=['',f'### {tag}','',
               '| Subset | Correct / total | Actual score |','|---|---:|---:|']
        for s,v in data['official_scores'].items():
            rows.append(f"| {s} | {v['correct']} / {v['n']} | {100*v['score']:.3f}% |")
        for budget,methods in data['summaries'].items():
            rows+=['',f'Budget: {budget} source labels.','',
                   '| Method | '+' | '.join(suites)+' | Primary MAE |',
                   '|---|'+'---:|'*(len(suites)+1)]
            for method,v in methods.items():
                cells=[f"{100*v['suites'][s]['predicted']:.3f}% / {v['suites'][s]['score_error_pp']:.3f}" for s in suites]
                rows.append(f'| {method} | '+' | '.join(cells)+f" | {v['primary_mae_pp']:.3f} |")
    rows+=['','## Conditional paired differences','',
           '2,000 question resamples within suite/subject; intervals condition on the '
           'already fitted models and do not remove target-inspection bias or include '
           'source-sampling variability. Negative means lower error for the first method.', '',
           '| Batch | Budget | Contrast | Unit | Difference | 95% interval |',
           '|---|---|---|---|---:|---:|']
    for tag,data in r['sets'].items():
        for b,comparisons in data['contrasts'].items():
            for name,c in comparisons.items():
                for unit,v in {'primary':c['primary'],**c['suites']}.items():
                    rows.append(f"| {tag} | {b} | {c['first']} − {c['second']} | {unit} | {v['delta_pp']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] |")
    rows+=['','## Costs, scope and integrity','',p['data_scale_interaction'],'',
           f"Source-only selection: {r['cost']['selection_seconds']:.2f}s; all predictions and replay: "
           f"{r['cost']['prediction_seconds']:.2f}s; evaluation: {r['seconds']:.2f}s. "
           'This is CPU analysis time, not online single-method latency. No new fitting, '
           'GPU use, prefill, full answers or labels. The 128/2,183 source-label budgets '
           'still include the historical labels used for training and development.', '',
           f"All {len(selection['checks'])} source-choice replay checks and {len(r['checks'])} final checks passed. "
           'All40 previous vectors were reproduced on each target set;64 vectors per '
           'set were saved before evaluation. Frozen code/model/data hashes are checked '
           'at every stage. Local report generation also checks frozen code and recomputes '
           'primary MAE from all individual-fit suite errors.', '',
           'Every fit, suite and subject metric is available in `evaluate.json` under '
           '`sets/*/all_metrics`, including NLL, Brier and AUROC; routing means are in '
           '`predict.json`. Raw arrays and weights remain on Modal.', '',
           f"Remote run: `{p['run']}`. Run `modal run control.py`; render this report with `python report.py`.", '']
    (HERE/'RESULTS.md').write_text('\n'.join(rows))
    print(json.dumps(dict(status='verified',prediction_vectors=128,metric_rows=448,
                         frozen_code_files=len(registration['code_sha256']))))


if __name__=='__main__':main()
