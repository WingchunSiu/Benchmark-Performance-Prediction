"""Uniform descriptors of the visible generated text, never of checker outputs."""

import re
from collections import defaultdict

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

WORDS = re.compile(r'(?u)\b\w+\b')
SHAPE_NAMES = ('log_words', 'log_line_breaks', 'symbol_rate', 'repeated_4gram',
               'first_repetition', 'middle_repetition', 'last_repetition',
               'first_novelty', 'middle_novelty', 'last_novelty')


def ngrams(tokens, n):
    return list(zip(*(tokens[j:] for j in range(n)), strict=False))


def repeated(tokens):
    windows = ngrams(tokens, 4)
    return (len(windows) - len(set(windows))) / max(1, len(windows))


def shape(response, prompt):
    words = WORDS.findall(response.casefold())
    thirds = [words[i * len(words) // 3:(i + 1) * len(words) // 3] for i in range(3)]
    prompt_words = set(WORDS.findall(prompt.casefold()))
    symbols = sum(not (c.isalnum() or c.isspace()) for c in response)
    values = [np.log1p(len(words)), np.log1p(response.count('\n')), symbols / max(1, len(response)), repeated(words)]
    values.extend(repeated(part) for part in thirds)
    values.extend(sum(word not in prompt_words for word in part) / max(1, len(part)) for part in thirds)
    return np.asarray(values), tuple(' '.join(part) for part in thirds)


def descriptors(records, traces):
    indices = sorted(traces)
    out = {i: shape(traces[i].response, records[i]['payload']['task']['text']) for i in indices}
    return out


def centered(matrix, groups, train, eligible):
    """Dev transform uses train group means and a shared residual scale, never dev labels."""
    result = np.zeros_like(matrix)
    for group in sorted(set(groups[train])):
        pool = train[groups[train] == group]
        apply = eligible[groups[eligible] == group]
        result[apply] = matrix[apply] - matrix[pool].mean(0)
    scale = np.maximum(.01, result[train].std(0))
    return (result / scale).clip(-8, 8).astype(np.float32)


def blocks(raw, train, dev, groups):
    """Only condition-train responses fit the representation. Absent rows never train any loss."""
    train = np.asarray([i for i in train if i in raw])
    dev = np.asarray([i for i in dev if i in raw])
    indices = np.r_[train, dev]
    text = [part for i in indices for part in raw[i][1]]
    lexical_pattern = r'(?u)\b\w{2,}\b'
    tfidf = TfidfVectorizer(token_pattern=lexical_pattern, min_df=4, max_features=8192,
                            ngram_range=(1, 2), sublinear_tf=True)
    svd = TruncatedSVD(12, random_state=467)
    txt_train = tfidf.fit_transform(text[:len(train) * 3])
    svd.fit(txt_train)
    projected = svd.transform(tfidf.transform(text)).reshape(len(indices), 36)
    surface = np.zeros((len(groups), len(SHAPE_NAMES)))
    semantic = np.zeros((len(groups), 36))
    surface[indices] = [raw[i][0] for i in indices]
    semantic[indices] = projected
    surface = centered(surface, groups, train, indices)
    semantic = centered(semantic, groups, train, indices)
    mask = np.zeros(len(groups), dtype=bool)
    mask[indices] = True
    return surface, semantic, mask, float(svd.explained_variance_ratio_.sum())


def permutation(train, y, group, trace, seed):
    rng = np.random.default_rng(seed + 779)
    by = defaultdict(list)
    for i in train:
        by[trace[i].origin, group[i], int(y[i])].append(i)
    p = np.arange(len(y))
    for ii in by.values():
        p[ii] = rng.permutation(ii)
    assert set(p[train]) == set(train)
    return p


def behavior_summary(raw, records, y):
    """Describe fit trajectories by pass/fail without implying causal attribution."""
    groups = defaultdict(list)
    for i, value in raw.items():
        row = records[i]
        if row['role'] != 'dev':
            groups[row['group'], int(y[i])].append(value[0])
    return {f'{g}/{a}': {'n': len(v), 'means': dict(zip(SHAPE_NAMES, np.asarray(v).mean(0).tolist(), strict=True))}
            for (g, a), v in sorted(groups.items())}
