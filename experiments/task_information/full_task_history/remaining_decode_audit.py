"""Length-only audit of existing answer-state inputs; export aggregates only."""
import hashlib
import json
from pathlib import Path
import statistics
import time

import modal

LOCAL = Path(__file__).resolve().parent
SOURCE = '/runs/cs467-general-task-prediction-20261119-v1/execution/answer_state_v1'
CHECKPOINTS = (32, 64, 128, 256)
app = modal.App('cs467-1b-remaining-decode-audit')
volume = modal.Volume.from_name('cs467-public-outcomes-20261023')


def summarize(lengths):
    total = sum(lengths)
    return {
        'questions': len(lengths),
        'total_response_tokens': total,
        'mean_response_tokens': statistics.mean(lengths),
        'median_response_tokens': statistics.median(lengths),
        'checkpoints': {
            str(k): {
                'unfinished_questions': sum(n > k for n in lengths),
                'unfinished_fraction': sum(n > k for n in lengths) / len(lengths),
                'remaining_response_tokens': sum(max(n-k, 0) for n in lengths),
                'remaining_fraction_of_all_response_tokens': sum(max(n-k, 0) for n in lengths) / total,
                'mean_remaining_tokens_per_unfinished_question': statistics.mean([n-k for n in lengths if n > k]) if any(n > k for n in lengths) else None,
            } for k in CHECKPOINTS
        },
    }


@app.function(image=modal.Image.debian_slim(python_version='3.11'), cpu=1,
              memory=1024, timeout=180, max_containers=1, scaledown_window=2,
              volumes={'/runs': volume})
def audit():
    volume.reload()
    path = Path(SOURCE) / 'inputs.jsonl'
    raw = path.read_bytes()
    # Token identities, text and outcomes never leave this container.
    rows = []
    for line in raw.splitlines():
        item = json.loads(line)
        rows.append((item['role'], item['group'], len(item['response_tokens'])))
    assert len(rows) == 2783
    for role, count in [('train', 2015), ('dev', 168), ('query', 600)]:
        assert sum(r[0] == role for r in rows) == count
    result = {
        'completed_unix': time.time(), 'source': str(path),
        'source_sha256': hashlib.sha256(raw).hexdigest(),
        'checkpoints': list(CHECKPOINTS),
        'scope': 'Descriptive length-only audit, no outcomes, new fitting, generation or GPU.',
        'interpretation': 'Remaining fractions are ceilings if all unfinished outputs were stopped. They are not measured useful savings. Prompt prefill, online checkpoint access and predictor cost are additional. Lengths use the existing retokenized saved output, not a new generation-token log.',
        'by_role': {}, 'query_by_subject': {},
    }
    for role in ['train', 'dev', 'query']:
        result['by_role'][role] = summarize([r[2] for r in rows if r[0] == role])
    for group in sorted({r[1] for r in rows if r[0] == 'query'}):
        lengths = [r[2] for r in rows if r[0] == 'query' and r[1] == group]
        assert len(lengths) == 200
        result['query_by_subject'][group] = summarize(lengths)
    return result


@app.local_entrypoint()
def main():
    result = audit.remote()
    (LOCAL / 'remaining_decode_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result['by_role']['query'], indent=2))
