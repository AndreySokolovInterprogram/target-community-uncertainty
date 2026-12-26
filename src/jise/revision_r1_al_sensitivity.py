"""Measure sensitivity to stratified starting sets on the published outer folds."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from jise.active_learning import BUDGETS, STEP, clf
from jise.common import N_FOLDS, PROC, RAW, RES, SPLIT_SEED, load_groups, save_json, sha256

TEXT = 'title_desc_masked'
EMBEDDINGS = PROC / f'emb_e5base_{TEXT}.npy'
FOLDS = RES / 'groups' / f'folds_{TEXT}.csv'
OUT = RES / 'revision_r1' / 'al_sensitivity'
START_SIZES = (10, 20, 50)
START_SEEDS = tuple(range(20))
STRATEGIES = ('random', 'uncertainty')


def stratified_starts(labels, rng):
    """Use nested random samples with class counts proportional to the fold pool."""
    negative, positive = (rng.permutation(np.flatnonzero(labels == label)) for label in (0, 1))
    for size in START_SIZES:
        n_positive = int(round(size * len(positive) / len(labels)))
        indices = np.concatenate((negative[:size - n_positive], positive[:n_positive]))
        yield size, np.sort(indices)


def run_pair(x_pool, x_test, y_pool, y_test, start, acquisition_seed):
    all_indices = np.arange(len(y_pool))
    for strategy in STRATEGIES:
        rng = np.random.default_rng(acquisition_seed)
        labeled = start
        for budget in BUDGETS[BUDGETS.index(len(start)):]:
            classifier = clf().fit(x_pool[labeled], y_pool[labeled])
            probabilities = classifier.predict_proba(x_test)
            predictions = probabilities.argmax(axis=1)
            yield dict(strategy=strategy, n_labeled=budget, accuracy=accuracy_score(y_test, predictions),
                       macro_f1=f1_score(y_test, predictions, average='macro'),
                       auc=roc_auc_score(y_test, probabilities[:, 1]),
                       pos_share_labeled=y_pool[labeled].mean())
            if budget == BUDGETS[-1]:
                break
            rest = np.setdiff1d(all_indices, labeled)
            if strategy == 'random':
                acquired = rng.choice(rest, STEP, replace=False)
            else:
                positive_probability = classifier.predict_proba(x_pool[rest])[:, 1]
                order = np.argsort(np.abs(positive_probability - 0.5), kind='stable')
                acquired = rest[order[:STEP]]
            labeled = np.concatenate((labeled, acquired))


def experiment(embeddings, labels, folds):
    rows = []
    for fold in range(N_FOLDS):
        test = folds == fold
        pool = ~test
        x_pool, x_test = embeddings[pool], embeddings[test]
        y_pool, y_test = labels[pool], labels[test]
        seen_starts = {size: set() for size in START_SIZES}
        for seed in START_SEEDS:
            fold_seed = 1000 * fold + seed
            rng = np.random.default_rng(fold_seed)
            for size, start in stratified_starts(y_pool, rng):
                key = tuple(start)
                if key in seen_starts[size] or len(start) != size or len(np.unique(y_pool[start])) != 2:
                    raise ValueError(f'Invalid stratified start for fold {fold}, seed {seed}, size {size}')
                seen_starts[size].add(key)
                for row in run_pair(x_pool, x_test, y_pool, y_test, start, 10_000 + fold_seed):
                    rows.append(dict(n_initial=size, fold=fold, start_seed=seed, **row))
        print(f'Completed fold {fold}', flush=True)
    return pd.DataFrame(rows)


def summarize(runs):
    paired = runs.pivot(index=['n_initial', 'n_labeled', 'fold', 'start_seed'],
                        columns='strategy', values='accuracy')
    paired['uncertainty_win'] = paired['uncertainty'] > paired['random']
    paired['tie'] = paired['uncertainty'] == paired['random']
    paired['delta'] = paired['uncertainty'] - paired['random']
    summary = paired.groupby(level=['n_initial', 'n_labeled']).agg(
        n_pairs=('delta', 'size'), uncertainty_win_share=('uncertainty_win', 'mean'), tie_share=('tie', 'mean'),
        delta_mean=('delta', 'mean'),
        random_mean=('random', 'mean'), random_std=('random', 'std'),
        random_p10=('random', lambda x: x.quantile(0.10)), random_p90=('random', lambda x: x.quantile(0.90)),
        uncertainty_mean=('uncertainty', 'mean'), uncertainty_std=('uncertainty', 'std'),
        uncertainty_p10=('uncertainty', lambda x: x.quantile(0.10)),
        uncertainty_p90=('uncertainty', lambda x: x.quantile(0.90)),
    ).reset_index()
    if not summary['n_pairs'].eq(N_FOLDS * len(START_SEEDS)).all():
        raise ValueError('Every condition and budget must include every fold and start seed')
    return summary


def plot_curves(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plotted = summary.loc[summary['n_initial'] == START_SIZES[0]]
    fig, axis = plt.subplots(figsize=(7.1, 4.0), layout='constrained')
    for strategy, color, marker in [('random', '#176B9C', 'o'), ('uncertainty', '#BA4C16', 's')]:
        budgets = plotted['n_labeled']
        axis.fill_between(budgets, plotted[f'{strategy}_p10'], plotted[f'{strategy}_p90'],
                          color=color, alpha=0.16, linewidth=0)
        axis.plot(budgets, plotted[f'{strategy}_mean'], color=color, marker=marker, markersize=4,
                  linewidth=2, label=strategy.capitalize())
    axis.set(xlabel='Labeled communities', ylabel='Test accuracy', xticks=BUDGETS)
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.set_axisbelow(True)
    axis.grid(axis='y', color='#DCE2E7')
    axis.spines[['top', 'right']].set_visible(False)
    axis.legend(loc='lower right', frameon=False, title='Mean and 10th–90th percentile band')
    fig.savefig(path, dpi=300, metadata={'Software': None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embeddings', type=Path, default=EMBEDDINGS)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    expected_hash = (RAW / 'SHA256SUMS').read_text().split()[0]
    if sha256(RAW / 'vk_groups_dataset.xlsx') != expected_hash:
        raise ValueError('Input dataset SHA-256 does not match the repository manifest')
    groups = load_groups(TEXT)
    folds = pd.read_csv(FOLDS)
    columns = ['group_id', 'label', 'dup_group']
    pd.testing.assert_frame_equal(groups[columns], folds[columns], check_dtype=False)
    embeddings = np.load(args.embeddings)
    if (embeddings.shape != (len(groups), 768) or embeddings.dtype != np.float32
            or not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-6, rtol=0)):
        raise ValueError('Expected normalized 768-dimensional embeddings in dataset row order')
    metadata_path = args.embeddings.with_suffix('.json')
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if (metadata['text'], metadata['prefix'], metadata['max_seq_length']) != (TEXT, 'query: ', 256):
            raise ValueError('Embedding metadata does not match the published text protocol')

    started = perf_counter()
    runs = experiment(embeddings, groups['label'].to_numpy(), folds['fold'].to_numpy())
    summary = summarize(runs)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / 'runs.csv', index=False)
    summary.to_csv(out / 'curve_data.csv', index=False)
    plot_curves(summary, out / 'accuracy_curves.png')
    save_json(dict(text=TEXT, dataset_sha256=expected_hash, folds_sha256=sha256(FOLDS),
                   embeddings_sha256=sha256(args.embeddings), split_seed=SPLIT_SEED, start_seeds=START_SEEDS,
                   start_sizes=START_SIZES, budgets=BUDGETS, step=STEP, plotted_start_size=START_SIZES[0],
                   start_sampling='Nested within-class permutations with proportional rounded quotas',
                   start_rng='1000 * fold + start_seed', acquisition_rng='10000 + 1000 * fold + start_seed',
                   spread='Sample standard deviation and linear percentiles across fold–seed pairs',
                   paired_win='Strictly higher test accuracy at the same fold, start seed and budget',
                   elapsed_seconds=perf_counter() - started), out / 'protocol.json')


if __name__ == '__main__':
    main()
