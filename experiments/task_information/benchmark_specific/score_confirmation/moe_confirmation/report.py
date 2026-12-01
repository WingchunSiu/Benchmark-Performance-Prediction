"""Aggregate-only report; never reads raw prompts or prediction vectors locally."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    r=json.loads((HERE/'evaluate.json').read_text());p=json.loads((HERE/'protocol.json').read_text())
    assert all(r['checks'].values())
    names={'mmlu_near_fresh':'MMLU physics (44)','mmlu_broad_fresh':'MMLU business/economics/psychology (103)',
           'gpqa_main_fresh':'GPQA Main fresh subset (249)'}
    order=['gpqa_main_fresh','mmlu_near_fresh','mmlu_broad_fresh']
    c=r['contrasts']['2183']['logistic_score']['primary']
    rows=['# Independent new-item confirmation of aligned-reader MoE','',
          'Frozen Qwen3-1.7B; November 29, 2026. The reader format, weights, scalers and source-dev '
          'choices are reused unchanged. No new training or parameter selection. All 40 prediction '
          'vectors were locked before any of the 396 new official solver answers were generated.', '',
          '## Main result','',
          f"Full-budget primary score MAE: logistic **{r['summaries']['2183']['logistic_score']['primary_mae_pp']:.2f} pp**, "
          f"MLP **{r['summaries']['2183']['mlp_score']['primary_mae_pp']:.2f} pp**, "
          f"MoE **{r['summaries']['2183']['domain_moe']['primary_mae_pp']:.2f} pp**. "
          f"MoE minus logistic: **{c['delta_pp']:+.2f} pp**, paired 95% interval "
          f"**[{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]**.", '',
          '**The registered overall MoE improvement did not reproduce.** GPQA absolute error '
          'improves from 9.95 to 8.46 pp, while physics error rises from 1.74 to 3.87 pp; '
          'broad error moves from 2.73 to 2.60 pp. The physics point regression exceeds the '
          'registered 1-pp margin, although its paired interval crosses zero. The original '
          'aligned reader remains in use; the dedicated-format/token branch stays stopped.', '',
          'The already frozen **NLL-selected logistic control** is most accurate among the '
          'registered full-budget methods: primary MAE **1.02 pp**, with GPQA/physics/broad '
          'errors **0.90/1.15/0.74 pp**. Uniform experts attain **2.42 pp**. These controls '
          'were included before new outcomes, with no new selection or fitting. The main '
          'evaluation criterion remains score error; NLL describes how that logistic '
          'configuration was previously selected on source development data.', '',
          'Primary MAE is the equal-weight mean of GPQA and MMLU-physics whole-subset absolute '
          'score errors, computed separately for each stored fit and then averaged. '
          'MMLU-broad is a separately reported safeguard. These are subset scores under the '
          'fixed official answering/grading protocols, not full benchmark leaderboard scores.', '',
          '| New subset | Official correct / total | Actual score |', '|---|---:|---:|']
    for s in order:
        v=r['official_scores'][s];rows.append(f"| {names[s]} | {v['correct']} / {v['n']} | {100*v['score']:.2f}% |")
    rows+=['','## Prediction versus observation and belief update','',
           'The saved prediction was a low-to-moderate-confidence 0–2 pp primary reduction '
           'from MoE. The observed change is +0.32 pp, with a conditional paired interval '
           '[−2.12,+0.74]. Its GPQA advantage reproduces, but the combined gain and MMLU '
           'safeguards do not. New MMLU-near contains only 44 physics questions, and broad '
           'is business-heavy; the earlier mixed-subject units and these fresh subsets '
           'are not interchangeable.', '',
           'The NLL-selected logistic control was also better on the earlier aligned queries '
           '(primary 4.17 versus score-selected logistic 7.49 and MoE 5.81). Its new-item '
           'result strengthens the case for retaining this existing simple predictor. '
           'For full-budget logistic, source score selection chose C=1e-5 with dev '
           'subject MAE 5.00; NLL selection chose C=1e-4 with MAE 5.11 and lower dev NLL '
           '(0.613 versus 0.645). Thus a 0.12-pp source-dev score advantage chose the '
           'configuration with worse target score estimation. Sensitivity of aggregate '
           'source-dev selection to limited groups is a plausible explanation to test, '
           'not a demonstrated cause or a general claim that NLL always selects better.', '',
           'At 128 source labels, MoE primary MAE is 11.19 versus logistic-score 9.24, '
           'MLP-score 9.75, NLL-selected logistic 5.42, and uniform experts 5.01. '
           'MoE still overestimates GPQA (46.98% predicted versus 28.11% actual). The '
           'full-budget result should not be described as the same few-label performance.', '',
           'The next discriminating question is whether the selection rule stays reliable '
           'across independently drawn source/development samples, with the same architecture '
           'and fixed target evaluation. This is a proposal, not an initiated sweep. '
           'No new configuration is fitted or target-tuned after this confirmation.', '',
           'Registered decisions:','', '```json',json.dumps(r['conclusion'],indent=2),'```','',
           'A negative primary difference with its interval entirely below zero supports the '
           'registered conditional confirmation. MMLU point regressions above 1 pp and '
           'confidence bounds for 1-pp noninferiority are reported separately. These intervals '
           'condition on the already fitted predictors; they do not include new source-sample '
           'training variability or establish generalization to new benchmark families/checkpoints.', '',
           '## All frozen methods and budgets','',
           'Source budgets include both train and development labels: 128 = 96 + 32; '
           '2,183 = 2,015 + 168. Table cells show mean predicted score / mean per-run absolute '
           'error. The means of predictions are descriptive, not an evaluated ensemble. '
           'Logistic and expert procedures give identical results across the retained seed '
           'labels because their inputs and fitting are deterministic. MLP full-budget '
           'primary errors are 7.98, 1.41 and 4.90 pp; all three enter the reported 4.76 pp. '
           'The source samples are fixed, so these are not three independent source draws.', '']
    for budget,methods in r['summaries'].items():
        rows += ['',f'### Source labels: {budget}','',
                 '| Method | GPQA predicted / AE | Physics predicted / AE | Broad predicted / AE | Primary MAE |',
                 '|---|---:|---:|---:|---:|']
        for method,v in methods.items():
            cells=[f"{100*v['suites'][s]['predicted']:.2f}% / {v['suites'][s]['score_error_pp']:.2f}" for s in order]
            rows.append(f"| {method} | "+' | '.join(cells)+f" | {v['primary_mae_pp']:.2f} |")
    rows+=['','The MoE and uniform-expert procedures retain their separately source-selected '
           'expert regularization; the contrast does not isolate the gate while holding expert '
           'weights identical. Source-subject rate uses available subject metadata, unlike '
           'the learned predictors and gate, whose inputs contain no target category labels.', '',
           '## Paired comparisons','',
           '| Budget | MoE minus baseline | Unit | AE difference | Paired 95% interval |',
           '|---|---|---|---:|---:|']
    for budget,contrasts in r['contrasts'].items():
        for method,v in contrasts.items():
            for unit,c in {'primary':v['primary'],**v['suites']}.items():
                rows.append(f"| {budget} | {method} | {unit} | {c['delta_pp']:+.3f} | [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] |")
    rows+=['','## Individual fits and secondary diagnostics','',
           '| Fit | Subset | Predicted (%) | AE (pp) | Subject MAE (pp) | NLL | Brier | AUROC |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for fit,suites in r['all_metrics'].items():
        for s,v in suites.items():
            auc='undefined' if v['auroc'] is None else f"{v['auroc']:.4f}"
            rows.append(f"| {fit} | {s} | {100*v['predicted']:.3f} | {v['score_error_pp']:.3f} | "
                        f"{v['subject_mae_pp']:.3f} | {v['nll']:.5f} | {v['brier']:.5f} | {auc} |")
    rows+=['','Per-subject outcomes and errors for every fit are retained in `evaluate.json` '
           'under `all_metrics`. Frozen method selections are in `prepare.json`. '
           'Gate weights/expert forecast aggregates are in `predict.json`.', '',
           '## Direct target sampling and measured costs','',
           'Direct sampling purchases target outcomes; it is a different label budget from '
           'source-only transfer. Estimates below use 5,000 uniform draws without replacement '
           'from each fixed subset, without selecting questions using the predictor.', '',
           '| Subset | Target labels | MAE (pp) | RMSE (pp) |','|---|---:|---:|---:|']
    for s,budgets in r['direct_target_sampling'].items():
        for b,v in budgets.items(): rows.append(f"| {s} | {b} | {v['mae_pp']:.3f} | {v['rmse_pp']:.3f} |")
    cost=r['cost'];prefill=cost['prefill']
    rows+=['',f"Prefill extraction stage: {prefill['seconds']:.2f} s, including model loading; "
           f"frozen-head prediction/replay: {cost['prediction_seconds']:.2f} s. "
           f"MMLU generation: {cost['mmlu']['seconds']:.2f} s; GPQA generation: {cost['gpqa']['seconds']:.2f} s. "
           'Generation timers exclude model startup. Stage timers are not a matched deployment '
           'latency benchmark. Source label acquisition and historical fitting are prior costs '
           'that can be amortized over these new subsets.', '',
           '| Subset | Reader prefill seconds | Reader prompt tokens |','|---|---:|---:|']
    for s,v in prefill['by_suite'].items(): rows.append(f"| {s} | {v['seconds']:.3f} | {v['prompt_tokens']} |")
    rows+=['','## Membership, implementation and integrity','',p['scope'],'',
           'Identity screening started from the earlier globally audited MMLU pool and a new '
           'scan of project records/reservations and protected identity hashes. GPQA excludes '
           'all 198 previous Diamond Record IDs; one further GPQA and one remaining MMLU item '
           'were excluded by the predeclared lexical rule before outcomes. Every retained '
           'item was evaluated; no post-generation filtering or regrading.', '',
           'The unavailable simple-evals Main CSV URL was replaced by the author archive at '
           '`56686c06f5e19865c153de0fdb11be3890014df7`, while retaining the unchanged simple-evals '
           'constructor, prompt and scorer at `652c89d0ca9df547706735883097e9537d40dc47`. '
           'Option permutations were generated on the complete 448-row Main list before '
           'restricting evaluation to the fixed fresh subset. MMLU uses author implementation '
           '`f418b116db00b065c2aea046518d8fcf74d39872` and the original exemplar-backoff, '
           'generation and returned second-save scoring, including random fallback.', '',
           f"All {len(r['checks'])} recorded integrity checks passed. Parent forecast replay, "
           'frozen source/model/code hashes, input content, official token matching and score '
           'replay are checked. Preparation failures and fixes, all before new predictor features '
           'or answers, are described in `preparation_issues.json`.', '',
           'Run `modal run confirm.py`; regenerate this aggregate-only report with `python report.py`. '
           f"Raw data and model artifacts stay on Modal `{p['run']}`. "
           'The original protocol and source snapshots are retained there under `code`.', '']
    from mechanism_audit import report_rows
    rows += report_rows()
    (HERE/'RESULTS.md').write_text('\n'.join(rows))


if __name__=='__main__':main()
