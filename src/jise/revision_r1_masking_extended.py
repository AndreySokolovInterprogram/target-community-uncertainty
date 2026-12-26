"""Repeat the sparse baseline after removing further food-related words and food emoji."""

import re

import numpy as np
import pandas as pd

from jise.common import N_FOLDS, RAW, RES, SPLIT_SEED, inner_val_split, load_groups, sha256
from jise.revision_r1_masking import OUT, TEXT, audit_text
from jise.tfidf_lr import C_GRID, lr, tfidf_features

FOOD_EMOJI = '🍣🍕🍔🍱🍟🌯🥙🍢🍤🥟🥧🍙🍜🍲🥘🍝🌮🥡🍛🍽🍴'
EMOJI = re.compile(f'[{FOOD_EMOJI}]')
EXTRA = re.compile(rf'\w*(?:фуд|шашлыч|picca|pitsa)\w*|\beda\b|[{FOOD_EMOJI}]', re.IGNORECASE)


def extended_mask(text):
    """Apply the strict mask, then remove the additional words and emoji."""
    return EXTRA.sub('', audit_text(text)[0]).strip()


def write_counts(groups):
    rows = []
    for name, pattern in (('food_emoji', EMOJI), ('any_additional_cue', EXTRA)):
        found = groups['text'].map(lambda text: bool(pattern.search(text))).to_numpy()
        for population, label in (('delivery', 1), ('other', 0)):
            subset = groups['label'].to_numpy() == label
            count, total = int((found & subset).sum()), int(subset.sum())
            rows.append(dict(cue=name, population=population, count=count, total=total, share=count / total))
    counts = pd.DataFrame(rows)
    counts.to_csv(OUT / 'extended_counts.csv', index=False)
    return counts


def evaluate(groups, folds):
    labels = groups['label'].to_numpy()
    text = np.array([extended_mask(value) for value in groups['text']], dtype=object)
    rows = []
    for k in range(N_FOLDS):
        te = np.flatnonzero(folds == k)
        pool = np.flatnonzero(folds != k)
        tr, va = inner_val_split(groups.iloc[pool], SPLIT_SEED + k)
        tr, va = pool[tr], pool[va]
        xtr, (xva, xte) = tfidf_features(text[tr], [text[va], text[te]])
        c = max(C_GRID, key=lambda value: (lr(value).fit(xtr, labels[tr]).predict(xva) == labels[va]).mean())
        accuracy = (lr(c).fit(xtr, labels[tr]).predict(xte) == labels[te]).mean()
        rows.append(dict(feature='tfidf_lr', masking='extended', fold=k, selected_c=c, accuracy=accuracy))
        print(f'tfidf_lr extended fold {k}: {accuracy:.5f}', flush=True)
    return pd.DataFrame(rows)


def main():
    if sha256(RAW / 'vk_groups_dataset.xlsx') != (RAW / 'SHA256SUMS').read_text().split()[0]:
        raise ValueError('Input dataset SHA-256 does not match the repository manifest')
    groups = load_groups(TEXT)
    folds = pd.read_csv(RES / 'groups' / f'folds_{TEXT}.csv')
    columns = ['group_id', 'label', 'dup_group']
    pd.testing.assert_frame_equal(groups[columns], folds[columns], check_dtype=False)
    print(write_counts(groups).to_string(index=False))

    runs = evaluate(groups, folds['fold'].to_numpy())
    original = pd.read_csv(OUT / 'accuracy_by_fold.csv').query("feature == 'tfidf_lr' and masking == 'original'")
    runs['original_accuracy'] = original.set_index('fold')['accuracy'].reindex(runs['fold']).to_numpy()
    runs['delta'] = runs['accuracy'] - runs['original_accuracy']
    runs.to_csv(OUT / 'extended_accuracy_by_fold.csv', index=False)
    print(f"mean {runs['accuracy'].mean():.4f}; delta {100 * runs['delta'].mean():+.2f} "
          f"± {100 * runs['delta'].std():.2f} percentage points")


if __name__ == '__main__':
    main()
