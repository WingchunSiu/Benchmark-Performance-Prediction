"""Post-hoc algebra on saved aggregates; no fitting, raw tasks, or new forecasts."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build():
    files = [HERE/'predict.json', HERE/'evaluate.json', HERE.parent/'reader_heads.json']
    lock, result, heads = [json.loads(p.read_text()) for p in files]
    rows = {}
    for budget in ['128', '2183']:
        suites = {}
        diagnostics = lock['diagnostics'][budget+'__domain_moe__s467']
        for suite, d in diagnostics.items():
            m = result['summaries'][budget]['domain_moe']['suites'][suite]
            uniform = sum(d['mean_expert_forecasts'])/3
            b = uniform-m['actual']
            delta = m['predicted']-uniform
            assert math.isclose((b+delta)**2-b*b, 2*b*delta+delta*delta, abs_tol=1e-12)
            suites[suite] = dict(actual=m['actual'], learned_gate_forecast=m['predicted'],
                same_experts_uniform_forecast=uniform, same_experts_uniform_ae_pp=100*abs(b),
                learned_gate_ae_pp=m['score_error_pp'], signed_bias_change_pp=100*delta,
                sum_gate_expert_covariance=m['predicted']-sum(
                    g*p for g,p in zip(d['mean_gate'],d['mean_expert_forecasts'])))
        trials = heads['trials'][budget+'__aligned_existing']['domain_moe']
        rows[budget] = dict(suites=suites,
            same_experts_uniform_primary_mae_pp=sum(suites[s]['same_experts_uniform_ae_pp']
                for s in ['mmlu_near_fresh','gpqa_main_fresh'])/2,
            learned_gate_primary_mae_pp=result['summaries'][budget]['domain_moe']['primary_mae_pp'],
            score_selected=heads['selection'][budget+'__aligned_existing']['domain_moe'],
            lowest_stored_pooled_dev_nll=min(trials, key=lambda r:(r['dev_nll'],r['c'],r['gate_c'])))
    audit = dict(date='2026-11-30', status='Post-hoc aggregate algebra; original predictions and gates unchanged.',
        identity='uniform mean = average of expert means; b_moe = b_uniform + delta; squared-error change = 2*b_uniform*delta + delta^2.',
        budgets=rows,
        nll_caveat='Stored MoE dev_nll is pooled per-question NLL, whereas the registered logistic selection is equal-subject macro NLL. These minima identify a selection sensitivity, not a completed matched NLL-selected MoE evaluation.',
        source_sha256={str(p.relative_to(HERE.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (HERE/'mechanism_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def report_rows():
    a=build()
    rows=['','## Mechanism audit: hold expert weights fixed (November 30)','',
          'This is a post-hoc calculation from saved aggregate expert forecasts, not a new '
          'fit or prospective test. The uniform forecast for exactly the selected MoE experts '
          'is the mean of their three saved mean forecasts. Unlike the separately selected '
          'uniform-experts method, this comparison changes only routing.', '',
          '| Source labels | Subset | Same experts, uniform AE | Learned gate AE |',
          '|---|---|---:|---:|']
    for budget,b in a['budgets'].items():
        for suite,v in b['suites'].items():
            rows.append(f"| {budget} | {suite} | {v['same_experts_uniform_ae_pp']:.3f} | {v['learned_gate_ae_pp']:.3f} |")
        rows.append(f"| {budget} | primary | {b['same_experts_uniform_primary_mae_pp']:.3f} | {b['learned_gate_primary_mae_pp']:.3f} |")
    rows += ['',
        'For fixed expert weights, write b = mean(uniform forecast − outcome), and '
        'delta = mean(MoE forecast − uniform forecast). Then the exact squared score-error '
        'change is 2*b*delta + delta². Absolute score error improves under precisely the '
        'same sign condition. Full-budget routing lowers the GPQA estimate by 3.22 pp '
        'and the physics estimate by 3.20 pp. The former corrects overestimation; the '
        'latter increases underestimation. Primary AE is consequently 6.182 versus 6.168 pp. '
        'At 128 labels routing increases primary AE from 5.007 to 11.187 pp.', '',
        'The learned gate is supervised to predict source subject (math/chemistry/engineering), '
        'not expert outcome-prediction reliability. Each expert is fitted on its subject only. '
        'A domain mixture is justified when the target task is covered by stable expert '
        'conditionals and routing probabilities transfer. New subjects and benchmark shifts '
        'make those assumptions substantive. These facts support examining partitioning and '
        'selection rather than inferring a capacity ceiling from the observed result.', '',
        'The saved full-budget pooled dev-NLL minimum uses expert C_reference=1e-4 and '
        'gate C_reference=.001 (NLL .60859, dev subject MAE 5.495), while score selection '
        'uses 1e-5/.1 (NLL .63415, MAE 5.094). Logistic used equal-subject macro NLL; '
        'therefore this pooled-NLL minimum is not yet a matched selection control. '
        'No target results for a newly NLL-selected MoE are computed here.', '',
        '**Predictions, not measured results:** with moderate confidence, symmetric '
        'source-dev NLL selection will improve the currently score-selected MoE, but '
        'stable superiority to the strongest pooled logistic across fresh domain mixtures '
        'is less likely. A shared pooled predictor with strongly regularized expert '
        'residuals should be more reliable than independent per-subject fits, especially '
        'at 128 labels. These hypotheses require matched selection and domain-held-out '
        'evaluation; no training or sweep has been launched.', '',
        'Whole-subset accuracy of the NLL-selected logistic is real under the registered '
        'metric, but the GPQA subject biases are −6.77 pp (biology), +7.55 (chemistry), '
        'and −5.04 (physics). Their weighted cancellation contributes to the 0.90-pp '
        'whole-subset error. Different subject mixtures can therefore change its ranking.', '',
        'Mechanism references: [Jacobs et al., adaptive mixtures of local experts](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf); '
        '[Ben-David et al., domain adaptation assumptions](https://link.springer.com/article/10.1007/s10994-009-5152-4). '
        'The score-bias identities above are direct algebra for our estimator, not claims '
        'that either reference proves these experimental conclusions.', '']
    return rows


if __name__ == '__main__':
    a=build()
    print(json.dumps({b:{k:v[k] for k in ['same_experts_uniform_primary_mae_pp','learned_gate_primary_mae_pp']}
                      for b,v in a['budgets'].items()}))
