"""Recheck exported aggregate arithmetic and frozen local code; no raw task data."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    read = lambda name: json.loads((HERE / name).read_text())
    manifest, result, lock = read('prepare.json'), read('evaluate.json'), read('predict.json')
    protocol = read('protocol.json')
    assert all(result['checks'].values()) and len(result['all_metrics']) == 40
    assert sum(s['n'] for s in result['official_scores'].values()) == 396
    for suite, values in result['official_scores'].items():
        assert math.isclose(values['score'], values['correct'] / values['n'])
        assert values['n'] == protocol['query_counts'][suite]
    primary = protocol['evaluation']['primary_suites']
    for budget, methods in result['summaries'].items():
        for method, summary in methods.items():
            prefix = budget + '__' + method
            fits = [v for k, v in result['all_metrics'].items()
                    if k == prefix or k.startswith(prefix + '__')]
            assert len(fits) == (1 if method.startswith('source_') else 3)
            errors = []
            for fit in fits:
                for suite, values in fit.items():
                    expected = 100 * abs(values['predicted'] - values['actual'])
                    assert math.isclose(expected, values['score_error_pp'], abs_tol=1e-10)
                    assert values['actual'] == result['official_scores'][suite]['score']
                errors.append(sum(fit[s]['score_error_pp'] for s in primary) / len(primary))
            assert math.isclose(sum(errors)/len(errors), summary['primary_mae_pp'], abs_tol=1e-10)
            assert all(math.isclose(a, b, abs_tol=1e-10)
                       for a, b in zip(errors, summary['primary_by_seed']))
        for baseline, contrast in result['contrasts'][budget].items():
            delta = methods['domain_moe']['primary_mae_pp'] - methods[baseline]['primary_mae_pp']
            assert math.isclose(delta, contrast['primary']['delta_pp'], abs_tol=1e-10)
    for remote, digest in manifest['code_sha256'].items():
        suffix = Path(remote).relative_to('/root/score_confirmation')
        assert hashlib.sha256((HERE.parent/suffix).read_bytes()).hexdigest() == digest, suffix
    assert result['hashes']['predictions'] == lock['predictions_sha256']
    assert result['hashes']['manifest'] == lock['manifest_sha256']
    assert lock['parent_replay']['all_match'] and lock['parent_replay']['vectors'] == 40
    assert all(lock['locked_unix'] < result['cost'][s]['started_unix'] for s in ['mmlu', 'gpqa'])
    print(json.dumps(dict(status='passed', frozen_code_files=len(manifest['code_sha256']),
                          prediction_vectors=40, subset_metric_rows=120,
                          exported_integrity_checks=len(result['checks']), questions=396)))


if __name__ == '__main__':
    main()
