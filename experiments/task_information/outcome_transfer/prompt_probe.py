"""Bounded audit of WILD inputs against archived conversations, not a fit stage."""
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

import modal

HERE = Path(__file__).resolve().parent
OUTPUT = Path('/runs/cs467-outcome-transfer-20261120-v1')
REVISION = '06af2cc48c351a9c67b9caec4dff7d1c43d451dd'
BASE = f'https://huggingface.co/datasets/kensho/WILD-raw/resolve/{REVISION}'
SHARDS = {0: 463904152, 7: 457833222, 14: 253898788}
MAX_RANGE, MAX_PER_SHARD = 192 << 20, 208 << 20
app = modal.App('cs467-outcome-transfer-prompt-probe')
volume = modal.Volume.from_name('cs467-public-outcomes-20261023')
image = modal.Image.debian_slim(python_version='3.11').pip_install('pyarrow==20.0.0')


class RangeFile(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.pos, self.fetched = url, size, 0, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, position, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + position
        if self.pos < 0:
            raise ValueError('negative position')
        return self.pos

    def read(self, size=-1):
        start = self.pos
        stop = self.size if size < 0 else min(self.size, start + size)
        if start >= stop:
            return b''
        if stop - start > MAX_RANGE or self.fetched + stop - start > MAX_PER_SHARD:
            raise ValueError(f'raw read limit exceeded: request={stop - start}, fetched={self.fetched}')
        req = Request(self.url, headers={'Range': f'bytes={start}-{stop - 1}'})
        with urlopen(req, timeout=30) as sr:
            if sr.status != 206 or sr.headers.get('Content-Range') != f'bytes {start}-{stop - 1}/{self.size}':
                raise ValueError('unexpected parquet range response')
            out = sr.read(stop - start + 1)
        if len(out) != stop - start:
            raise ValueError('short parquet range response')
        self.pos = stop
        self.fetched += len(out)
        return out


def prompt_comparison(question, raw):
    """Do not expose response text. Reject records requiring role inference."""
    messages = json.loads(raw)
    if not isinstance(messages, list) or not messages or messages[-1].get('role') != 'assistant':
        return 'unrecognized_conversation', None
    prefix = messages[:-1]
    if [m.get('role') for m in prefix] not in (['user'], ['system', 'user']):
        return 'not_single_turn', None
    if not all(isinstance(m.get('content'), str) for m in prefix):
        return 'nontext_prompt', None
    user = prefix[-1]['content']
    outcome = ('exact_user' if question == user else 'question_embedded' if question in user else 'different_user')
    outcome += '_system' if len(prefix) == 2 else '_no_system'
    digest = hashlib.sha256(json.dumps([(m['role'], m['content']) for m in prefix]).encode()).hexdigest()
    return outcome, digest


@app.function(image=image, volumes={'/runs': volume}, cpu=2, memory=4096, timeout=450, retries=0)
def probe():
    import pyarrow.parquet as pq

    volume.reload()
    audit = json.loads((OUTPUT / 'audit.json').read_text())
    candidates = set(audit['candidate_sources'])
    blocks = {(r['task'], *r['item_id']) for r in json.loads((OUTPUT / 'quarantine.json').read_text())}
    keys = ['task', 'subtask', 'item_id']
    items = {tuple(row[k] for k in keys): row['question']
             for row in pq.read_table(OUTPUT / 'items.parquet', columns=keys + ['question']).to_pylist()
             if row['task'] in candidates and tuple(row[k] for k in keys) not in blocks}
    result = {'raw_revision': REVISION, 'input_columns': keys + ['model', 'conversation'],
              'shards': {}, 'by_source': {}, 'scope': 'Inspect metadata of three shards and compare up to eight eligible rows per source in any of four evenly spaced groups within the byte cap. No outcomes or answers read as separate columns, no response text or payloads saved. Prompt-level screen only; conversation payloads are not approved fit data.'}
    counts = defaultdict(Counter)
    hashes = defaultdict(lambda: defaultdict(set))
    for shard, size in SHARDS.items():
        url = f'{BASE}/data-{shard:05d}-of-00015.parquet'
        with RangeFile(url, size) as remote:
            pf = pq.ParquetFile(remote)
            groups = sorted({i * (pf.num_row_groups - 1) // 3 for i in range(4)})
            skipped = {}
            conv = pf.schema.names.index('conversation')
            for group in groups:
                table = pf.read_row_group(group, columns=keys + ['model'], use_threads=False)
                chosen, by_source = [], Counter()
                for idx, row in enumerate(table.to_pylist()):
                    key = tuple(row[k] for k in keys)
                    if key in items and by_source[key[0]] < 8:
                        chosen.append((idx, key, row['model']))
                        by_source[key[0]] += 1
                if not chosen:
                    continue
                nbytes = pf.metadata.row_group(group).column(conv).total_compressed_size
                if nbytes > MAX_RANGE or nbytes + remote.fetched > MAX_PER_SHARD - (4 << 20):
                    skipped[group] = nbytes
                    continue
                col = pf.read_row_group(group, columns=['conversation'], use_threads=False)['conversation']
                for idx, key, model in chosen:
                    variant, digest = prompt_comparison(items[key], col[idx].as_py())
                    counts[key[0]][variant] += 1
                    if digest is not None:
                        hashes[key[0]][key].add((model, digest))
            result['shards'][str(shard)] = {'groups': groups, 'oversize_groups': skipped,
                                            'bytes_requested': remote.fetched}
        print(f'Checked shard {shard}', flush=True)
    for task, variants in sorted(counts.items()):
        paired = [entries for entries in hashes[task].values() if len({m for m, _ in entries}) > 1]
        result['by_source'][task] = {'comparison': dict(variants), 'items_sampled_across_models': len(paired),
                                     'cross_model_prompt_variation': sum(len({d for _, d in entries}) > 1 for entries in paired)}
    return result


@app.local_entrypoint()
def main():
    result = probe.remote()
    (HERE / 'prompt_probe.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
