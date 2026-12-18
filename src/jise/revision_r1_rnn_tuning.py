"""Select recurrent and convolutional configurations on fixed inner splits."""

import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from jise.common import MODEL_SEEDS, N_FOLDS, RAW, RES, SPLIT_SEED, inner_val_split, load_groups, save_json, sha256

TEXT = 'title_desc_masked'
OUT = RES / 'revision_r1' / 'rnn_tuning'
WIDTHS = {'cnn': (64, 128), 'lstm': (16, 64, 128), 'gru': (16, 64, 128)}
DROPOUTS = (0.0, 0.3)
EPOCHS, PATIENCE = 20, 2
METRICS = ['accuracy', 'macro_f1', 'auc', 'ece', 'brier']


def fit(model_name, width, dropout, seed, data, evaluate):
    from jise.keras_nn import BATCH, NUM_WORDS, keras, layers
    from jise.metrics import all_metrics
    from sklearn.utils.class_weight import compute_class_weight

    x_tr, x_va, x_te, y_tr, y_va, y_te = data
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    inp = keras.Input(shape=(x_tr.shape[1],), dtype='int32')
    x = layers.Embedding(NUM_WORDS, 32)(inp)
    if model_name == 'cnn':
        x = layers.Conv1D(width, 8, activation='relu')(x)
        x = layers.GlobalMaxPooling1D()(x)
        x = layers.Dense(128, activation='relu')(x)
        if dropout:
            x = layers.Dropout(dropout)(x)
    else:
        recurrent = layers.LSTM if model_name == 'lstm' else layers.GRU
        x = recurrent(width, dropout=dropout)(x)
    model = keras.Model(inp, layers.Dense(2, activation='softmax')(x))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    early = keras.callbacks.EarlyStopping(monitor='val_accuracy', mode='max', patience=PATIENCE,
                                         restore_best_weights=True)
    weights = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_tr)
    started = perf_counter()
    history = model.fit(x_tr, keras.utils.to_categorical(y_tr, 2),
                        validation_data=(x_va, keras.utils.to_categorical(y_va, 2)),
                        class_weight=dict(enumerate(weights)), callbacks=[early],
                        batch_size=BATCH, epochs=EPOCHS, verbose=0).history['val_accuracy']
    result = dict(epochs=len(history), best_epoch=int(np.argmax(history)) + 1,
                  val_accuracy=float(max(history)), fit_sec=perf_counter() - started)
    if evaluate:
        metrics = all_metrics(model.predict(x_te, batch_size=512, verbose=0), y_te)
        result.update({name: float(metrics[name]) for name in METRICS})
    return result


def checkpoint(path, **run):
    if path.exists():
        saved = json.loads(path.read_text())
        if any(saved[key] != value for key, value in run.items() if key != 'data'):
            raise ValueError(f'Checkpoint protocol mismatch in {path}')
        return saved
    config = {key: value for key, value in run.items() if key != 'data'}
    print('Starting', path.stem, flush=True)
    result = {**config, **fit(run['model_name'], run['width'], run['dropout'],
                             run['seed'], run['data'], run['evaluate'])}
    temporary = path.with_suffix('.tmp')
    save_json(result, temporary)
    temporary.replace(path)
    print(f"Completed {path.stem} in {result['fit_sec']:.0f} s", flush=True)
    return result


def run_fold(groups, folds, fold, out):
    from jise.keras_nn import encode, tf

    root = out / 'checkpoints'
    root.mkdir(parents=True, exist_ok=True)
    with (root / f'fold_{fold}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tf.config.experimental.enable_op_determinism()
        te = np.flatnonzero(folds == fold)
        pool = np.flatnonzero(folds != fold)
        tr_rel, va_rel = inner_val_split(groups.iloc[pool], SPLIT_SEED + fold)
        tr, va = pool[tr_rel], pool[va_rel]
        text, labels = groups['text'].to_numpy(), groups['label'].to_numpy()
        x_tr, (x_va, x_te), _, _ = encode(text[tr], [text[va], text[te]])
        data = (x_tr, x_va, x_te, labels[tr], labels[va], labels[te])
        for family, widths in WIDTHS.items():
            runs = [checkpoint(root / f'grid_{family}_f{fold}_w{width}_d{dropout}.json',
                               model_name=family, fold=fold, width=width, dropout=dropout, seed=0,
                               evaluate=False, data=data)
                    for width in widths for dropout in DROPOUTS]
            best = max(runs, key=lambda row: row['val_accuracy'])
            for seed in MODEL_SEEDS:
                checkpoint(root / f'test_{family}_f{fold}_s{seed}.json',
                           model_name=family, fold=fold, width=best['width'], dropout=best['dropout'],
                           seed=seed, evaluate=True, data=data)


def summarize(out):
    root = out / 'checkpoints'
    grid_paths = sorted(root.glob('grid_*.json'))
    test_paths = sorted(root.glob('test_*.json'))
    if len(grid_paths) != N_FOLDS * len(DROPOUTS) * sum(map(len, WIDTHS.values())):
        raise ValueError('Grid search is incomplete')
    if len(test_paths) != N_FOLDS * len(WIDTHS) * len(MODEL_SEEDS):
        raise ValueError('Outer evaluation is incomplete')
    grid, tests = (pd.DataFrame(json.loads(path.read_text()) for path in paths)
                   for paths in (grid_paths, test_paths))
    tests.to_csv(out / 'test_by_fold_seed.csv', index=False)
    grid.to_csv(out / 'validation_grid.csv', index=False)
    baseline = pd.read_csv(RES / 'groups' / TEXT / 'table_all_variants.csv')
    baseline = baseline.loc[baseline['variant'] == 'single'].set_index('key')
    fold_metrics = tests.groupby(['model_name', 'fold'])[METRICS].mean()
    chosen = tests[['model_name', 'fold', 'width', 'dropout']].drop_duplicates()
    rows = []
    for family in WIDTHS:
        choices = chosen.loc[chosen.model_name == family].sort_values('fold')
        row = dict(model=family, parameters_by_fold=', '.join(
            f'f{r.fold}={r.width}/{r.dropout:g}' for r in choices.itertuples()),
            search_fit_seconds=grid.loc[grid.model_name == family, 'fit_sec'].sum(),
            evaluation_fit_seconds=tests.loc[tests.model_name == family, 'fit_sec'].sum())
        row['total_fit_seconds'] = row['search_fit_seconds'] + row['evaluation_fit_seconds']
        for metric in METRICS:
            row[f'{metric}_before'] = baseline.loc[family, metric]
            row[f'{metric}_before_std'] = baseline.loc[family, f'{metric}_std']
            row[f'{metric}_after'] = fold_metrics.loc[family, metric].mean()
            row[f'{metric}_after_std'] = fold_metrics.loc[family, metric].std()
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / 'summary.csv', index=False)
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds', type=int, nargs='+', choices=range(N_FOLDS), default=range(N_FOLDS))
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--summarize-only', action='store_true')
    parser.add_argument('--defer-summary', action='store_true')
    args = parser.parse_args()
    if not args.summarize_only:
        if sha256(RAW / 'vk_groups_dataset.xlsx') != (RAW / 'SHA256SUMS').read_text().split()[0]:
            raise ValueError('Input dataset SHA-256 does not match the repository manifest')
        groups = load_groups(TEXT)
        folds = pd.read_csv(RES / 'groups' / f'folds_{TEXT}.csv')
        columns = ['group_id', 'label', 'dup_group']
        pd.testing.assert_frame_equal(groups[columns], folds[columns], check_dtype=False)
        for fold in args.folds:
            run_fold(groups, folds.fold.to_numpy(), fold, args.output_dir)
    if args.summarize_only or not args.defer_summary:
        summarize(args.output_dir)


if __name__ == '__main__':
    main()
