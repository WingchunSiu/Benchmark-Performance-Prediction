"""Validate aggregate exports and update the existing experiment report."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKER = '## Completed 1.7B pre/post-answer diagnostic — November 27'


def read(name):
    return json.loads((HERE / name).read_text())


def main():
    result = read('answer_state_results.json')
    protocol = read('answer_state_protocol.json')
    fit = read('answer_state_fit.json')
    prepare = read('answer_state_prepare.json')
    extracted = read('answer_state_extract.json')
    assert result['protocol'] == protocol
    assert all(result['checks'].values())
    assert hashlib.sha256((HERE / 'answer_state_fit.json').read_bytes()).hexdigest() == result['fit_lock_sha256']
    assert set(result['arms']) == set(protocol['arms']) | {'training_subject_constant'}
    assert prepare['counts'] == {'train': 2015, 'dev': 168, 'query': 600}
    assert fit['baseline_prediction_max_error'] < 1e-6
    assert extracted['new_solver_answers'] == 0 and extracted['causal_suffix_replacement_exact']
    assert all(fit['selected_indices'][name] == min(range(3), key=lambda i: fit['dev_nll'][name][i]) for name in protocol['arms'])
    arms = result['arms']
    rows = []
    for name in [*protocol['arms'], 'training_subject_constant']:
        m = arms[name]['metrics']
        rows.append(f"| {name} | {m['nll']:.4f} | {m['brier']:.4f} | {100*m['accuracy']:.2f}% | {m['score_mae_pp']:.2f} | {m['auroc']:.4f} |")
    contrasts = []
    for name, v in result['contrasts'].items():
        if name.startswith('training_subject_constant'):
            continue
        d, ci = v['delta'], v['ci95']
        contrasts.append(f"| {name} | {d['nll']:+.5f} [{ci['nll'][0]:+.5f}, {ci['nll'][1]:+.5f}] | {d['brier']:+.5f} [{ci['brier'][0]:+.5f}, {ci['brier'][1]:+.5f}] |")
    subject_rows = []
    for g in protocol['data']['subjects']:
        cells = []
        for name in ['prefill_cached', 'post_answer', 'prefill_plus_post', 'prefill_plus_length']:
            m = arms[name]['groups'][g]
            cells.append(f"{m['nll']:.4f} / {100*m['accuracy']:.1f}%")
        subject_rows.append('| ' + g + ' | ' + ' | '.join(cells) + ' |')
    trials = []
    for name in protocol['arms']:
        for i, v in enumerate(result['candidate_grid'][name]):
            trials.append(f"| {name} | {v['C_reference']:g}{' *' if i == fit['selected_indices'][name] else ''} | {v['train_nll']:.4f} | {v['dev_nll']:.4f} | {v['query']['nll']:.4f} |")
    primary = result['contrasts']['post_answer__minus__prefill_cached']
    d = primary['delta']
    text = f'''{MARKER}

**Scope:** a controlled endpoint diagnostic for the fixed Qwen3-1.7B solver. Post-answer arms observe the complete saved response, so their scores describe a privileged comparator. The deployable pre-answer reference and all official solver outcomes remain unchanged.

[Registered hypothesis and predictions](answer_state_protocol.json) · [Aggregates](answer_state_results.json) · [Extraction](answer_state_extract.json) · [Fit lock](answer_state_fit.json) · [Runner](answer_state.py)

### Hypothesis, precedents, and controls

The working hypothesis was that the selected prefill state exposes less readily learnable outcome information than the state after actual answering. The saved prediction was about −.020 macro NLL, lower Brier, with moderate-low confidence. The previously stated +.050 AUROC expectation was retained as auxiliary; the user clarified that the research target is predicting the outcome of each task–solver pair, not recovering a latent difficulty order. The primary support rule is ΔNLL ≤ −.010, its paired interval below zero, and lower Brier.

Completed related experiments were checked first: historical 8B future-confidence teacher/distillation, 1.7B short-prefix replay on shifted subjects, and trajectory SFT/behavior-mode supervision. This comparison specifically supplies the full-answer endpoint on the current 1.7B covered-domain data. It adds no new solver answers and does not restart those training branches.

All arms use the same 2,015 cleaned training questions, 168 development questions and 600 covered-domain queries (200 per subject). Prefill and post-answer heads each receive 2,048 normalized-state coordinates, train-only standardization and the same three-penalty logistic selection procedure. The prefill replay checks numerical consistency. Fusion retains both states; the length control appends observed response length with matched block energy. Length alone gets a separate three-point low-dimensional penalty grid. Exact definitions and grids are in the protocol. The queries were previously inspected and constitute regression evidence.

### Outcome prediction

NLL and Brier are primary probability-error measurements; accuracy uses the fixed .5 threshold. Score MAE averages absolute errors over subjects. AUROC is an auxiliary diagnostic. All entries average subjects equally.

| Arm | NLL | Brier | Accuracy | Subject score MAE (pp) | Auxiliary AUROC |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

| Paired comparison, candidate minus reference | ΔNLL [95% CI] | ΔBrier [95% CI] |
|---|---:|---:|
{chr(10).join(contrasts)}

Intervals use 2,000 paired question resamples within the three fixed subjects, conditional on the fitted predictors. They do not measure total retraining uncertainty. Fits are deterministic; development choices are locked before the query outcome array is opened.

| Subject | Prefill NLL / accuracy | Post-answer | Prefill + post | Prefill + length |
|---|---:|---:|---:|---:|
{chr(10).join(subject_rows)}

### Saved prediction versus observation

Observed post-minus-prefill ΔNLL is **{d['nll']:+.5f}**, ΔBrier **{d['brier']:+.5f}**, and auxiliary ΔAUROC **{d['auroc']:+.5f}**. The primary support rule is **{'met' if result['primary_support_rule_met'] else 'not met'}**. Interpretation and the ensuing decision are recorded in the current research notes after inspecting the complete comparison, including the length and fusion controls.

The endpoint point estimates improve more than the saved −.020 NLL expectation, and Brier/accuracy intervals favor the endpoint. Its primary NLL interval nevertheless crosses zero, so the registered primary rule is not met. The predeclared fusion control has ΔNLL −.03838 [−.05797, −.01807], lower Brier and higher fixed-threshold accuracy. Fusion also improves NLL over the prefill-plus-length control: −.03214 [−.04875, −.01489]. All three subjects have lower NLL with either endpoint or fusion; endpoint-only engineering accuracy falls from 67.5% to 63.5%, while fusion retains 67.5%. The matched penalty grid favors post over pre in NLL at all three C values, so the point-estimate difference is not solely a different development choice.

**Belief update:** increase confidence that adding the saved post-answer state supplies useful outcome information to the current prefill-based predictor in this 1.7B readout/data setting. The strongest resolved NLL evidence is the registered secondary fusion contrast. The length control does not account for that gain. This localizes a useful information/representation difference; it does not establish which part can be obtained before answering. Retain the original deployable prefill head. Do not automatically start another SFT, scalar-teacher distillation or architecture sweep: their completed precedents remain relevant. The next method hypothesis should explain how to expose or learn the useful signal before completion.

Per-question prediction improvement and aggregate score accuracy are distinct observations: subject score MAE changes from 2.07 pp for prefill to 3.13 pp for endpoint and 2.70 pp for fusion. The official solver score is unchanged.

### Development selection and training gaps

An asterisk marks the development-selected penalty. Every candidate was locked before scoring; none is selected on query results. C_actual = C_reference × 600/2015.

| Arm | C_reference | Train NLL | Dev macro NLL | Query macro NLL |
|---|---:|---:|---:|---:|
{chr(10).join(trials)}

### Input integrity and execution

All {len(result['checks'])} remote artifact/selection checks and 3 local numerical tests pass. Exact prompt joins cover all 2,783 rows; no answer is generated, rewritten or truncated. Saved answer text is re-tokenized, without inventing a terminal token. Empty answers: {prepare['empty_responses']}; maximum replay length: {prepare['max_replay_tokens']} tokens. GPU inputs contain token IDs and provenance only; no gold/scorer/outcome fields. The same-shape suffix-replacement check leaves the prompt state exactly unchanged. Cached/replayed prefill cosine mean/min: {extracted['cached_prefill_cosine_mean']:.8f}/{extracted['cached_prefill_cosine_min']:.8f}. Original baseline maximum probability discrepancy: {fit['baseline_prediction_max_error']:.3g}.

One A100-80GB extraction took {extracted['seconds']:.1f} seconds, processed {extracted['processed_tokens']:,} replay tokens and used {extracted['peak_gpu_gib']:.2f} GiB peak allocated GPU memory. {fit['fits']} CPU fits took {fit['seconds']:.1f} seconds; scoring took {result['execution']['score_seconds']:.1f} seconds. Startup/image/network overhead is additional. All raw responses, token IDs, features, forecasts and fitted artifacts remain at `{protocol['destination']}` on Modal. No new 8B work.

Reproduce: `modal run experiments/task_information/full_task_history/answer_state.py --stage pipeline`, then `python3 experiments/task_information/full_task_history/build_answer_state_report.py`.
'''
    path = HERE / 'RESULTS.md'
    old = path.read_text().split(MARKER)[0].rstrip()
    path.write_text(old + '\n\n' + text)
    print('Aggregate export checks passed; existing RESULTS.md updated.')


if __name__ == '__main__':
    main()
