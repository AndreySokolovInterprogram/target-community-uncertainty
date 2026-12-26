"""Evaluate a completed blind audit. From the repository root, with PYTHONPATH=src:

python -m jise.revision_r1_hard_negatives --check
python -m jise.revision_r1_hard_negatives --workbook _context/hard_negatives/completed.xlsx

Use the private key.csv from the same sample. Requires the original training workbook;
full e5 evaluation also requires the sentence-transformers environment from embed.py.
No labels are imputed. The output includes only aggregates. Do not pool 5N repeated
predictions as independent observations. Wilson intervals describe the sampled mix,
not a prevalence-weighted estimate for all communities.
"""
import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from jise.common import (N_FOLDS, RAW, RES, ROOT, SPLIT_SEED, group_folds,
                         inner_val_split, load_groups, norm_text, sha256)
from jise.embed import MODELS
from jise.query_terms import mask_text
from jise.tfidf_lr import C_GRID, lr, tfidf_features

PRIVATE = ROOT / '_context' / 'hard_negatives'
OUT = RES / 'revision_r1' / 'hard_negatives'
LABELS = ('да', 'нет', 'непонятно')
TYPES = ('A', 'B', 'C')


def read_sample(workbook, key_file):
    key = pd.read_csv(key_file).set_index('number')
    if (key.empty or not key.index.is_unique or not key.vk_id.is_unique or not key.type.isin(TYPES).all()
            or set(key.index) != set(range(1, len(key) + 1))):
        raise ValueError('Invalid or incomplete sample key')
    if sha256(RAW / 'vk_groups_dataset.xlsx') != (RAW / 'SHA256SUMS').read_text().split()[0]:
        raise ValueError('Training workbook checksum mismatch')
    raw = pd.read_excel(RAW / 'vk_groups_dataset.xlsx').fillna('')
    ids = set(raw['ID_группы'].astype(int))
    keys = {norm_text(f'{a}\n{b}') for a, b in zip(raw['Название'], raw['Описание'])}
    book = load_workbook(workbook, read_only=True)
    rows = []
    for number, url, title, desc, answer, _ in book['разметка'].iter_rows(min_row=2, max_col=6, values_only=True):
        if number is None and url is None:
            continue
        if number not in key.index or not title or not desc:
            raise ValueError('Missing number or text')
        vk_id = int(key.at[number, 'vk_id'])
        if url != f'https://vk.com/club{vk_id}':
            raise ValueError('Sample key mismatch')
        text = f'{title}\n{desc}'.strip()
        normalized = norm_text(text)
        if vk_id in ids or normalized in keys:
            raise ValueError('Training overlap or duplicate candidate')
        ids.add(vk_id)
        keys.add(normalized)
        label = str(answer or '').strip().lower()
        if label and label not in LABELS:
            raise ValueError('Unexpected annotation')
        rows.append((key.at[number, 'type'], mask_text(text).strip(), label))
    book.close()
    if len(rows) != len(key):
        raise ValueError('Missing sample rows')
    return pd.DataFrame(rows, columns=['type', 'text', 'label'])


def wilson(x, n):
    if not n:
        return np.nan, np.nan
    z = NormalDist().inv_cdf(.975)
    center = (x + z*z/2) / (n + z*z)
    delta = z * np.sqrt(x*(n-x)/n + z*z/4) / (n + z*z)
    return max(0., center-delta), min(1., center+delta)


def predict(features, y, tr, va, te, new):
    if features is None:
        x, (v, test, external) = tfidf_features(new[0][tr], [new[0][va], new[0][te], new[1]])
    else:
        x, v, test, external = features[tr], features[va], features[te], features[len(y):]
    best = max(C_GRID, key=lambda c: (lr(c).fit(x, y[tr]).predict(v) == y[va]).mean())
    model = lr(best).fit(x, y[tr])
    return best, model.predict_proba(test)[:, 1], model.predict_proba(external)[:, 1]


def summarize(sample, model, fold, p, confidence, threshold, c):
    for kind in ('all', *TYPES):
        mask = np.ones(len(sample), dtype=bool) if kind == 'all' else sample.type.values == kind
        negative = mask & (sample.label.values == 'нет')
        n = int(negative.sum())
        fp = int(((p > .5) & negative).sum())  # argmax resolves a tie in favour of class 0
        review = confidence <= threshold
        lo, hi = wilson(fp, n)
        yield dict(model=model, fold=fold, category=kind, selected_C=c, threshold=threshold,
                   total=int(mask.sum()), unclear=int((mask & (sample.label.values == 'непонятно')).sum()),
                   negative_n=n, false_positive=fp, fpr=fp/n if n else np.nan,
                   wilson_low=lo, wilson_high=hi, referred_negative=int(review[negative].sum()),
                   referral_rate_negative=review[negative].mean() if n else np.nan,
                   referral_rate_all=review[mask].mean() if mask.any() else np.nan)


def evaluate(g, sample, model, features=None):
    """Individual fold thresholds; additional ensemble uses pooled OOF confidence."""
    if model == 'e5base' and features is None:
        raise ValueError('e5 requires embeddings')
    y = g.label.values
    fold = group_folds(g)
    oof = np.full(len(g), np.nan)
    predictions = []
    for k in range(N_FOLDS):
        outer = np.flatnonzero(fold != k)
        te = np.flatnonzero(fold == k)
        tr, va = inner_val_split(g.iloc[outer], SPLIT_SEED + k)
        c, test, p = predict(features, y, outer[tr], outer[va], te, (g.text.values, sample.text.values))
        oof[te] = test
        predictions.append(p)
        threshold = np.quantile(np.maximum(test, 1-test), .10)
        yield from summarize(sample, model, k, p, np.maximum(p, 1-p), threshold, c)
    if not np.isfinite(oof).all():
        raise ValueError('Missing held-out scores')
    # Supplemental deployment rule: a single probability per external community.
    p = np.mean(predictions, axis=0)
    threshold = np.quantile(np.maximum(oof, 1-oof), .10)
    yield from summarize(sample, model, 'mean_probability', p, np.maximum(p, 1-p), threshold, None)


def encode(texts, device):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.manual_seed(0)
    name, prefix = MODELS['e5base']
    encoder = SentenceTransformer(name, device=device)
    encoder.max_seq_length = 256
    return encoder.encode([prefix + t for t in texts], batch_size=32,
                          normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


def self_test():
    # Exercise both feature paths with artificial text and vectors, never real candidates.
    y = np.arange(400) % 2
    g = pd.DataFrame({'text': np.where(y, 'alpha alpha', 'beta beta'), 'label': y,
                      'dup_group': np.arange(len(y))})
    sample = pd.DataFrame({'type': list('AABC'), 'label': ['нет', 'нет', 'да', 'непонятно'],
                           'text': ['alpha alpha', 'beta beta', 'beta beta', 'alpha alpha']})
    features = np.eye(2)[np.r_[y, 1, 0, 0, 1]]
    for model, x in [('tfidf', None), ('e5base', features)]:
        rows = list(evaluate(g, sample, model, x))
        assert len(rows) == 24
        assert all(r['negative_n'] == 2 and r['false_positive'] == 1 for r in rows[::4])
        assert all(np.isnan(r['fpr']) for r in rows[2::4])
    np.testing.assert_allclose(wilson(1, 2), [.0945312, .9054688], atol=1e-6)
    print('Synthetic tests passed. No model quality estimated.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workbook', type=Path, default=PRIVATE / 'jise_hard_negatives.xlsx')
    parser.add_argument('--key', type=Path, default=PRIVATE / 'key.csv')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    sample = read_sample(args.workbook, args.key)
    missing = int((sample.label == '').sum())
    if args.check:
        print(f'Validated {len(sample)} rows; unanswered: {missing}. No inference.')
        return
    if missing or not (sample.label == 'нет').any():
        parser.error('Complete manual annotation with confirmed negatives required; no inference run.')
    g = load_groups('title_desc_masked')
    vectors = encode(g.text.tolist() + sample.text.tolist(), args.device)
    rows = list(evaluate(g, sample, 'tfidf')) + list(evaluate(g, sample, 'e5base', vectors))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / 'evaluation.csv', index=False)


if __name__ == '__main__':
    main()
