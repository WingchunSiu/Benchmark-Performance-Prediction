"""Create a readable summary from aggregate results only."""
import json
from pathlib import Path
D=Path(__file__).resolve().parent
r=json.loads((D/'evaluate.json').read_text());m=r['metrics'];t=r['training']
def loss(name,part='test_all'):return m[name][part]['nll']
def reduction(a,b,part='test_all'):return 100*(loss(b,part)-loss(a,part))/loss(b,part)
data_stats=json.loads((D/'data_summary.json').read_text())
agreement=100*(1-data_stats['all']['mixed_questions']/data_stats['all']['questions'])
labels={'word_problems':'Word problems only','easy_math':'Easy math only','harder_math':'Harder math only','broad_math':'Easy + harder math','mixed':'Word problems + easy + harder math','all_math':'All math','all_data':'All cleaned data, layer 24','all_data_final':'All cleaned data, final layer','all_data_length':'Length/count features','all_data_tfidf':'Word-frequency features','all_data_uncorrected':'Before percentage-label correction','breadth_budget':'More questions, one answer each','repeats_budget':'Fewer questions, two answers each','historical_mmlu':'Historical MMLU predictor','constant_all_data':'Constant training success rate'}
lines=['# Better training data improves pre-generation success prediction','', '28 October 2026. Fixed Qwen3-8B; all generation and feature extraction ran on Modal H100s.','',
'## Main findings','',
f'1. **Useful difficulty coverage improves transfer.** With 796 training questions and 1,592 answers per method, the mixed dataset reduces test probability loss by {reduction("mixed","word_problems"):.1f}% versus word problems alone and {reduction("mixed","easy_math"):.1f}% versus easy math alone. On the excluded counting/probability family, the reduction versus word problems is {reduction("mixed","word_problems","test_ood"):.1f}%.',
f'2. **The predicted probabilities become more accurate.** On counting/probability, the mixed-data predictor forecasts {100*m["mixed"]["test_ood"]["predicted"]:.1f}% success and observes {100*m["mixed"]["test_ood"]["observed"]:.1f}%. The historical MMLU predictor forecasts {100*m["historical_mmlu"]["test_ood"]["predicted"]:.1f}% on those same questions.',
f'3. **Question coverage is a productive use of the answer budget.** At 2,388 training answers, using 2,388 distinct questions once gives test loss {loss("breadth_budget"):.4f}, versus {loss("repeats_budget"):.4f} for 1,194 questions answered twice: {reduction("breadth_budget","repeats_budget"):.1f}% lower loss.',
'4. **Auditing found actionable data fixes.** Corrected percentage-unit grading and removed four ambiguous training word problems before fitting. The checker correction changed 18 training and six development answer labels.', '',
'## Dataset and collection','',
'- 3,160 questions and 9,360 generated answers: 2,400 training questions with two answers each; 260 development and 500 test questions with six answers each. The cleaned training pool has 2,396 questions.',
'- Training sources: GSM8K and five MATH topics—algebra, intermediate algebra, number theory, prealgebra, precalculus. The MATH pool contains 800 level-1/2 questions and 800 level-3/4/5 questions.',
'- Development includes 60 excluded geometry questions. Test includes 250 new questions from trained math families, 100 GSM8K questions, and 150 excluded counting/probability questions. Official test questions stay outside training and development.',
'- Fixed checkpoint revision `b968826d9c46dd6066d109eabc6255188de91218`; thinking disabled; temperature 0.7, top-p 0.8, top-k 20; 8,192 output-token limit. Prompt explicitly requests a boxed final answer.',
'- Reference-answer parsing, duplicate removal, pilot-question exclusion, pinned dataset revisions, recorded seeds, and question-level splits are implemented in the collection pipeline.',
'- All 9,272 outputs that reached their normal stop had a parseable final answer. Another 88 reached the length limit; stopping reason and answer grade are recorded separately.', '',
'## Matched training-data comparison','',
'Each method below uses 796 questions and 1,592 answers. Inputs are the same layer-24 representation type, followed by a regularized linear probability predictor. Regularization is selected on development questions. Loss is negative log likelihood (NLL): a score of probability prediction quality, where lower is better. Ranking is AUROC: higher is better, with 0.5 for chance ordering.','',
'| Training examples | All 500 test questions: loss | Familiar math: loss | New counting/probability: loss | Overall ranking |',
'|---|---:|---:|---:|---:|']
for n in ['word_problems','easy_math','harder_math','broad_math','mixed']:
 lines.append(f'| {labels[n]} | {loss(n):.4f} | {loss(n,"test_math_id"):.4f} | {loss(n,"test_ood"):.4f} | {m[n]["test_all"]["auc"]:.3f} |')
lines+=['','The mixed recipe contains 398 word problems, 199 easy math questions, and 199 harder math questions. Harder math alone also performs well: it supplies varied failure examples while preserving many successes. In the full 800-question source pools, easy math produced 38 failures and harder math produced 278 failures from 1,600 answers each.','',
'## Coverage versus repetition','',
'| Recipe | Questions | Answers per question | Total training answers | Test loss | Test ranking |',
'|---|---:|---:|---:|---:|---:|']
for n in ['breadth_budget','repeats_budget']:
 lines.append(f'| {labels[n]} | {t[n]["train_questions"]:,} | {t[n]["answers_per_question"]} | {t[n]["train_answers"]:,} | {loss(n):.4f} | {m[n]["test_all"]["auc"]:.3f} |')
lines+=['',f'The two sampled training answers have the same correctness outcome on {agreement:.1f}% of eligible questions. Broader coverage adds new problem structures; many second answers repeat an already observed outcome. Both conditions cover the same three source/difficulty pools in equal proportions. The broader condition uses the first sampled answer for every question. Evaluation uses all six answers to each test question.','',
'## Full-data and feature comparisons','',
'| Method | Training questions | Development selection loss | Test loss | Test ranking |',
'|---|---:|---:|---:|---:|']
for n in ['historical_mmlu','constant_all_data','all_math','all_data','all_data_final','all_data_length','all_data_tfidf','all_data_uncorrected']:
 lines.append(f'| {labels[n]} | {t[n]["train_questions"]:,} | {t[n]["development_score"]:.4f} | {loss(n):.4f} | {m[n]["test_all"]["auc"]:.3f} |')
lines+=['',
'The development-selected model is `all_data`: 2,396 questions, layer-24 features, C=0.01. Its test probability loss is 18.6% lower than the historical MMLU predictor on the same new questions. The historical predictor was trained on the earlier released answering records; all new-data conditions share the recorded collection policy.',
'',
'The data-size results point to regularization as the next fitting refinement. The full layer-24 head selected C=0.01 from development data, while the mixed and broader one-answer heads selected C=0.001. A smaller C penalizes large fitted weights more strongly. Those more strongly regularized heads transfer well. Future model selection will compare performance across several held-out training families to favor settings that work consistently across families.',
'',
'## Paired comparisons','',
'Intervals below resample test questions, keeping all six answers together. They compare loss on identical questions. Negative differences favor the first method.','',
'| Comparison | Mean test-loss difference | 95% interval |','|---|---:|---:|']
for key,label in [('mixed_minus_word_problems','Mixed − word problems'),('mixed_minus_easy_math','Mixed − easy math'),('breadth_budget_minus_repeats_budget','More questions once − fewer questions twice'),('all_data_minus_historical_mmlu','Full cleaned data − historical MMLU')]:
 q=r['comparisons'][key]['test_all'];a,b=q['ci95'];lines.append(f'| {label} | {q["nll_difference"]:.4f} | [{a:.4f}, {b:.4f}] |')
lines+=['',
'## Data decisions to carry forward','',
'- Keep a mixture of word problems and math, including substantial coverage of harder mathematical structures. These provide informative successes and failures.',
'- Spend the next training-answer budget primarily on more distinct questions. Continue repeated answers on evaluation questions to estimate success frequency.',
'- Keep the question-aware final-answer checker and ambiguity review in the data pipeline. Preserve original and corrected labels with their reasons.',
'- Use the successful mixed and broad one-answer predictors as baselines for the next collection. Compare regularization across held-out task families using development data.',
'',
'## Reproduction','',
'Code: `experiment.py` and `remote_run.py`. Protocol: `PROTOCOL.md`. Quality decisions: `quality_decisions.json` and `AUDIT.md`. Aggregate metrics: `evaluate.json`. All raw records, answers, vectors, and fitted heads remain on Modal in volume `cs467-public-outcomes-20261023`, run directory `/runs/cs467-data-quality-20261028-v1`.',
'',
'Example checkpoints: `fits/all_data/model.joblib`, `fits/mixed/model.joblib`, `fits/breadth_budget/model.joblib`. The prediction files were fixed before final test scoring. The final evaluation verified that training/development labels were identical to those used during fitting.']
(D/'RESULTS.md').write_text('\n'.join(lines)+'\n')
summary={'questions':3160,'generated_answers':9360,'eligible_train_questions':2396,'selected_before_test':r['selected'],'primary_data_recipe':'Mixed difficulty and task coverage; prioritize more distinct questions at fixed training-answer budget','matched_mixed_vs_word_problems_loss_reduction_pct':reduction('mixed','word_problems'),'unseen_family_loss_reduction_pct':reduction('mixed','word_problems','test_ood'),'breadth_vs_repeats_loss_reduction_pct':reduction('breadth_budget','repeats_budget'),'metrics':{n:{part:{k:m[n][part][k] for k in ['questions','nll','auc','predicted','observed']} for part in ['test_all','test_math_id','test_ood']} for n in ['mixed','all_data','breadth_budget','repeats_budget','historical_mmlu']}}
(D/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='metrics'},indent=2))
