"""Verify the masked run, stratify OOF accuracy and trace the full-pool comparison."""
import json
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from jise import stats_tests
from jise.common import (RAW, RES, SPLIT_SEED, group_folds, inner_val_split,
                         load_groups, sha256)
from jise.tfidf_lr import C_GRID

TEXT = 'title_desc_masked'
GROUPS = RES / 'groups'
PRED = GROUPS / 'preds' / TEXT
OUT = RES / 'revision_r1'


def save(folder, name, rows):
    path = OUT / folder
    path.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(path / name, index=False)


def verify():
    expected = (RAW / 'SHA256SUMS').read_text().split()[0]
    assert sha256(RAW / 'vk_groups_dataset.xlsx') == expected
    g = load_groups(TEXT)
    assert len(g) == 11612
    fold = group_folds(g)
    runs = defaultdict(dict)
    files = sorted(PRED.glob('*/*.npz'))
    assert len(files) == 160
    for path in files:
        model, suffix = path.stem.rsplit('_f', 1)
        k, _, seed = suffix.partition('_s')
        key = int(k), int(seed or 0)
        assert key not in runs[model]
        with np.load(path) as z:
            idx = np.flatnonzero(fold == int(k))
            np.testing.assert_array_equal(z['te_idx'], idx, err_msg=str(path))
            np.testing.assert_array_equal(z['y_te'], g.label.values[idx])
            runs[model][key] = dict(z)
    info = dict(rows=len(g), files=len(files), sha256=expected, split_seed=SPLIT_SEED,
                clusters=g.dup_group.nunique(), folds=len(np.unique(fold)))
    for model, target in [('e5base_lr', .9684), ('tfidf_lr', .9626)]:
        values = [np.mean(z['p_te'].argmax(1) == z['y_te']) for z in runs[model].values()]
        assert len(values) == 5 and round(np.mean(values), 4) == target
        info[model] = np.mean(values)
    save('protocol', 'checks.csv', [info])
    return g, fold, runs


def stratify(g, fold, runs):
    empty = g.dup_key.eq('').to_numpy()
    masks = {'empty': empty, 'other': ~empty}
    save('empty', 'classes.csv', [dict(subset=name, n=int(mask.sum()), share=mask.mean(),
        class0=int((g.label[mask] == 0).sum()), class1=int(g.label[mask].sum()),
        literal_blank=int(g.text[mask].eq('').sum())) for name, mask in masks.items()])
    reference = pd.read_csv(GROUPS / TEXT / 'table_all_variants.csv').set_index(['key', 'variant'])
    llm = pd.read_csv(GROUPS / TEXT / 'table_llm.csv').set_index('model')
    rows = []
    for model, runs_by_seed in sorted(runs.items()):
        seeds = sorted({s for _, s in runs_by_seed})
        sums = defaultdict(list)
        for k in range(5):
            zs = [runs_by_seed[k, s] for s in seeds]
            z = zs[0]
            if 'hard' in z:
                predictions = {'hard': z['hard'][None, :]}
            else:
                probs = np.stack([r['p_te'] for r in zs])
                predictions = {'single': probs.argmax(2)}
                if len(seeds) == 5:
                    predictions['ens5'] = probs.mean(0).argmax(1)[None, :]
                if 'p_te_mc' in z:
                    predictions['mc_dropout'] = z['p_te_mc'].mean(0).argmax(1)[None, :]
                if 'p_last_te' in z:
                    predictions['last_epoch'] = np.stack([r['p_last_te'].argmax(1) for r in zs])
            for variant, pred in predictions.items():
                correct = (pred == z['y_te']).mean(axis=0)
                sums[variant].append(correct)
        for variant, chunks in sums.items():
            ref = (llm.loc[model, 'accuracy'] if variant == 'hard'
                   else reference.loc[(model, variant), 'accuracy'])
            np.testing.assert_allclose(np.mean([c.mean() for c in chunks]), ref, atol=1e-12)
            pooled = np.empty(len(g))
            for k, chunk in enumerate(chunks):
                pooled[fold == k] = chunk
            rows.append(dict(model=model, variant=variant, empty_acc=pooled[empty].mean(),
                             other_acc=pooled[~empty].mean(), pooled_acc=pooled.mean()))
    save('empty', 'accuracy.csv', rows)


def trace(g, fold, runs):
    al = GROUPS / 'active_learning'
    full = pd.read_csv(al / 'al_full_pool.csv').set_index(['text', 'feat'])
    main = pd.read_csv(GROUPS / TEXT / 'table_all_variants.csv').set_index(['key', 'variant'])
    rows = []
    for feat in ['e5base', 'tfidf']:
        model = feat + '_lr'
        raw = pd.read_csv(al / f'al_raw_{feat}_{TEXT}.csv')
        pool = raw[raw.strategy == 'full_pool'].set_index('fold')
        assert sorted(pool.index) == list(range(5))
        for k in range(5):
            trf = np.flatnonzero(fold != k)
            tr, va = inner_val_split(g.iloc[trf], SPLIT_SEED + k)
            z = runs[model][k, 0]
            np.testing.assert_array_equal(z['va_idx'], trf[va])
            meta = json.loads((PRED / 'classic' / f'{model}_f{k}_s0.json').read_text())
            assert meta['C'] in C_GRID and pool.loc[k, 'n_labeled'] == len(trf)
            acc = (z['p_te'].argmax(1) == z['y_te']).mean()
            np.testing.assert_allclose(acc, meta['test_acc'])
            rows.append(dict(model=model, fold=k, train=len(tr), validation=len(va),
                             selected_C=meta['C'], main_acc=acc, pool=len(trf),
                             pool_C=1.0, pool_acc=pool.loc[k, 'accuracy']))
        np.testing.assert_allclose(pool.accuracy.mean(), full.loc[(TEXT, feat), 'full_acc'])
        np.testing.assert_allclose(np.mean([r['main_acc'] for r in rows if r['model'] == model]),
                                   main.loc[(model, 'single'), 'accuracy'])
    save('protocol', 'folds.csv', rows)
    summary = pd.DataFrame(rows).groupby('model')[['train', 'validation', 'main_acc', 'pool', 'pool_acc']]
    save('protocol', 'means.csv', summary.mean().reset_index())


def paired():
    # Keep the original outputs untouched and compare every column, including intervals.
    with TemporaryDirectory() as tmp, patch.object(stats_tests, 'OUT', Path(tmp)), redirect_stdout(StringIO()):
        stats_tests.main()
        result = pd.read_csv(Path(tmp) / 'paired_tests.csv')
        pd.testing.assert_frame_equal(result, pd.read_csv(GROUPS / 'stats/paired_tests.csv'),
                                      rtol=1e-10, atol=1e-18)
    save('protocol', 'paired_replay.csv', [dict(pairs=len(result), repeats=stats_tests.B,
                                                 columns_verified=len(result.columns))])


if __name__ == '__main__':
    data, folds, saved = verify()
    stratify(data, folds, saved)
    trace(data, folds, saved)
    paired()
    print('Verified masked predictions, reference tables, full-pool rows and paired tests.')
