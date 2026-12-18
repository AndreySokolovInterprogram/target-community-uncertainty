"""Audit residual search terms and compare original and stricter masking on fixed folds."""

import argparse
from collections import defaultdict
from functools import lru_cache
from math import sqrt
from pathlib import Path
import re
from statistics import NormalDist
from textwrap import wrap

import numpy as np
import pandas as pd

from jise.common import N_FOLDS, PROC, RAW, RES, SPLIT_SEED, inner_val_split, load_groups, save_json, sha256
from jise.embed import MODELS
from jise.query_terms import NEG_STEMS, POS_STEMS, TOKEN, is_query_token
from jise.tfidf_lr import C_GRID, lr, tfidf_features

TEXT = 'title_desc_masked'
OUT = RES / 'revision_r1' / 'masking'
ENCODER_REVISION = 'd128750597153bb5987e10b1c3493a34e5a4502a'
ENCODER_SHA256 = 'a18a44fad1d0b46ded15928144138cff1135d5cc8233bdd90be5f18822de09a7'
CLASSES = {0: 'прочее', 1: 'доставка'}
CATEGORIES = ('typo', 'transliteration', 'compound_or_hashtag', 'mixed_script', 'split_stem')
CATEGORY_LABELS = dict(zip(CATEGORIES, (
    'Опечатка', 'Транслитерация', 'Слитное слово или хештег', 'Смешение алфавитов', 'Разделитель внутри основы',
)))
STEMS = tuple(POS_STEMS + NEG_STEMS)
CYRILLIC_STEMS = tuple(s for s in STEMS if re.fullmatch('[а-яё]+', s))
LATIN = re.compile('[a-z]+')
CYRILLIC = re.compile('[а-яё]')
ASCII_LETTER = re.compile('[a-z]')
FRAGMENTS = re.compile(r'[^\W\d_]+(?:[_.·-][^\W\d_]+)+')
SEPARATOR = re.compile(r'[_.·-]')
TO_CYRILLIC = str.maketrans('abcehkmoptxy', 'авсенкмортху')
TO_LATIN = {right: left for left, right in TO_CYRILLIC.items()}

# Alternatives encode common Latin spellings of Russian letters and digraphs.
ROMAN = dict(zip('абвгдежзийклмнопрстуфхцчшщъыьэюя', (
    'a', 'b', 'v', 'g', 'd', 'e|ye', 'zh', 'z', 'i', 'y|i|j', 'k', 'l', 'm', 'n', 'o', 'p', 'r',
    's', 't', 'u', 'f', 'kh|h|x', 'ts|c', 'ch', 'sh', 'shch|sch', "'|", 'y|i', "'|", 'e', 'yu|iu|ju',
    'ya|ia|ja',
)))
ROMAN['ё'] = 'yo|io|e'
ROMAN_ALIASES = {'пицц': ('pitsa', 'pitza', 'picca', 'pizza'), 'суш': ('soush',)}
ROMAN_STEMS = {
    stem: re.compile('|'.join([
        ''.join(f'(?:{ROMAN[letter]})' for letter in stem),
        *ROMAN_ALIASES.get(stem, ()),
    ]))
    for stem in CYRILLIC_STEMS
}


def deletions(token):
    return (token[:i] + token[i + 1:] for i in range(len(token)))


TYPO_STEMS = {stem for stem in STEMS if len(stem) >= 5}
TYPO_LENGTHS = {len(stem) + edit for stem in TYPO_STEMS for edit in (-1, 0, 1)}
DELETED_STEMS = defaultdict(set)
SUBSTITUTIONS = defaultdict(set)
for _stem in TYPO_STEMS:
    for _position, _deletion in enumerate(deletions(_stem)):
        DELETED_STEMS[_deletion].add(_stem)
        SUBSTITUTIONS[(_position, _deletion)].add(_stem)


def typo_stems(token):
    """Find stems at Levenshtein distance at most one from the whole token."""
    if len(token) not in TYPO_LENGTHS:
        return set()
    matches = ({token} & TYPO_STEMS) | DELETED_STEMS.get(token, set())
    for position, deletion in enumerate(deletions(token)):
        matches |= SUBSTITUTIONS.get((position, deletion), set())
        if deletion in TYPO_STEMS:
            matches.add(deletion)
    return matches


@lru_cache(maxsize=65536)
def token_matches(token):
    token = token.lower()
    matches = [('typo', stem) for stem in typo_stems(token)]
    if LATIN.fullmatch(token):
        matches.extend(('transliteration', stem) for stem, pattern in ROMAN_STEMS.items() if pattern.match(token))
    matches.extend(('compound_or_hashtag', stem) for stem in STEMS if stem in token[1:])
    if CYRILLIC.search(token) and ASCII_LETTER.search(token):
        for normalized in {token.translate(TO_CYRILLIC), token.translate(TO_LATIN)}:
            if is_query_token(normalized):
                matches.append(('mixed_script', normalized))
    return tuple(sorted(set(matches)))


def audit_text(text):
    """Return the stricter text and original surface forms indexed by detection rule."""
    candidates = defaultdict(set)
    spans = []
    for match in TOKEN.finditer(text):
        token = match.group()
        matches = token_matches(token)
        if matches:
            spans.append(match.span())
            surface = '#' + token if match.start() and text[match.start() - 1] == '#' else token
            for category, stem in matches:
                candidates[category].add((surface, stem))
    for match in FRAGMENTS.finditer(text):
        surface = match.group()
        normalized = SEPARATOR.sub('', surface.lower())
        first_fragment = SEPARATOR.split(surface, maxsplit=1)[0].lower()
        for stem in STEMS:
            if len(first_fragment) < len(stem) and normalized.startswith(stem):
                # Keep any later fragments after the one that completes the stem.
                ends = [separator.start() for separator in SEPARATOR.finditer(surface)] + [len(surface)]
                stop = next(end for end in ends if len(SEPARATOR.sub('', surface[:end])) >= len(stem))
                spans.append((match.start(), match.start() + stop))
                candidates['split_stem'].add((surface[:stop], stem))
    if not spans:
        return text, candidates

    pieces, end = [], 0
    for start, stop in sorted(spans):
        if start >= end:
            pieces.append(text[end:start])
        end = max(end, stop)
    pieces.append(text[end:])
    return ''.join(pieces).strip(), candidates


def wilson(successes, total):
    p = successes / total
    z = NormalDist().inv_cdf(0.975)
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    half_width = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return max(0.0, center - half_width), min(1.0, center + half_width)


def write_counts(labels, candidates, out):
    flags = {category: np.array([category in row for row in candidates]) for category in CATEGORIES}
    flags['any'] = np.array([bool(row) for row in candidates])
    rows = []
    for category, found in flags.items():
        for name, subset in [('all', np.ones(len(labels), dtype=bool)), ('delivery', labels == 1), ('other', labels == 0)]:
            count, total = int((found & subset).sum()), int(subset.sum())
            low, high = wilson(count, total) if category == 'any' else (None, None)
            rows.append(dict(category=category, population=name, count=count, total=total,
                             share=count / total, wilson_95_low=low, wilson_95_high=high))
    pd.DataFrame(rows).to_csv(out / 'residue_counts.csv', index=False)


def write_manual_sample(groups, candidates, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    rng = np.random.default_rng(SPLIT_SEED)
    strata = [rng.choice(np.flatnonzero(groups['label'].to_numpy() == label), 50, replace=False)
              for label in CLASSES]
    indices = rng.permutation(np.concatenate(strata))
    book = Workbook()
    book.properties.creator = 'Kate-PSU'
    sheet = book.active
    sheet.title = 'Проверка остатков'
    sheet.append(['ID', 'Класс', 'Замаскированный текст', 'Найденные остатки', 'Остаток есть (да/нет)', 'Комментарий'])
    for index in indices:
        row = groups.iloc[index]
        found = candidates[index]
        descriptions = []
        for category in CATEGORIES:
            if category in found:
                examples = ', '.join(f'{token} → {stem}' for token, stem in sorted(found[category]))
                descriptions.append(f'{CATEGORY_LABELS[category]} ({examples})')
        details = '\n'.join(descriptions)
        sheet.append([int(row.group_id), CLASSES[row.label], row.text, details, None, None])
        # Community text is always literal, including when it begins with '='.
        for cell in sheet[sheet.max_row][2:4]:
            cell.data_type = 's'

    widths = {'A': 14, 'B': 13, 'C': 94, 'D': 48, 'E': 24, 'F': 35}
    for col, width in widths.items():
        sheet.column_dimensions[col].width = width
    for cell in sheet[1]:
        cell.fill = PatternFill('solid', fgColor='243D54')
        cell.font = Font(color='FFFFFF', bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical='center')
    sheet.row_dimensions[1].height = 30
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical='top')
        for cell in row[4:]:
            cell.fill = PatternFill('solid', fgColor='EBF4FB')
        lines = max(sum(max(1, len(wrap(line, width))) for line in (cell.value or '').splitlines())
                    for cell, width in ((row[2], 90), (row[3], 45)))
        sheet.row_dimensions[row[0].row].height = min(409, max(22, 14 * lines + 5))
    validation = DataValidation(type='list', formula1='"да,нет"', allow_blank=True, showErrorMessage=True)
    sheet.add_data_validation(validation)
    validation.add('E2:E101')
    sheet.freeze_panes = 'C2'
    sheet.auto_filter.ref = 'A1:F101'
    book.save(path)


def encode(texts, device, model_path):
    from sentence_transformers import SentenceTransformer
    import torch

    name, prefix = MODELS['e5base']
    torch.manual_seed(0)
    if model_path is None:
        model = SentenceTransformer(name, revision=ENCODER_REVISION, device=device)
    else:
        if sha256(model_path / 'model.safetensors') != ENCODER_SHA256:
            raise ValueError('Local weights differ from the pinned revision')
        model = SentenceTransformer(str(model_path), local_files_only=True, device=device)
    model.max_seq_length = 256
    for text in texts:
        yield model.encode([prefix + t for t in text], batch_size=32, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True).astype(np.float32)


def evaluate(groups, strict, folds, out, device, model_path):
    original = groups['text'].to_numpy()
    labels = groups['label'].to_numpy()
    splits = []
    for k in range(N_FOLDS):
        te = np.flatnonzero(folds == k)
        pool = np.flatnonzero(folds != k)
        tr, va = inner_val_split(groups.iloc[pool], SPLIT_SEED + k)
        splits.append((pool[tr], pool[va], te))

    rows = []
    for feature in ('tfidf_lr', 'dense_lr'):
        matrices = (None, None) if feature == 'tfidf_lr' else encode((original, strict), device, model_path)
        for variant, text, matrix in zip(('original', 'strict'), (original, strict), matrices):
            for k, (tr, va, te) in enumerate(splits):
                if matrix is None:
                    xtr, (xva, xte) = tfidf_features(text[tr], [text[va], text[te]])
                else:
                    xtr, xva, xte = matrix[tr], matrix[va], matrix[te]
                c = max(C_GRID, key=lambda value: (lr(value).fit(xtr, labels[tr]).predict(xva) == labels[va]).mean())
                accuracy = (lr(c).fit(xtr, labels[tr]).predict(xte) == labels[te]).mean()
                rows.append(dict(feature=feature, masking=variant, fold=k, selected_c=c, accuracy=accuracy))
                print(f'{feature} {variant} fold {k}: {accuracy:.4f}', flush=True)

    runs = pd.DataFrame(rows)
    runs.to_csv(out / 'accuracy_by_fold.csv', index=False)
    paired = runs.pivot(index=['feature', 'fold'], columns='masking', values='accuracy')
    paired['delta'] = paired['strict'] - paired['original']
    summary = paired.groupby('feature')[['original', 'strict', 'delta']].agg(['mean', 'std'])
    summary.columns = ['_'.join(column) for column in summary.columns]
    summary.to_csv(out / 'accuracy_summary.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--encoder-path', type=Path)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()

    expected_hash = (RAW / 'SHA256SUMS').read_text().split()[0]
    if sha256(RAW / 'vk_groups_dataset.xlsx') != expected_hash:
        raise ValueError('Input dataset SHA-256 does not match the repository manifest')
    groups = load_groups(TEXT)
    folds = pd.read_csv(RES / 'groups' / f'folds_{TEXT}.csv')
    columns = ['group_id', 'label', 'dup_group']
    pd.testing.assert_frame_equal(groups[columns], folds[columns], check_dtype=False)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    strict, candidates = zip(*(audit_text(text) for text in groups['text']))
    write_counts(groups['label'].to_numpy(), candidates, out)
    PROC.mkdir(parents=True, exist_ok=True)
    workbook = PROC / 'masking_manual_sample.xlsx'
    if not workbook.exists():
        write_manual_sample(groups, candidates, workbook)
    if not args.audit_only:
        evaluate(groups, np.array(strict, dtype=object), folds['fold'].to_numpy(), out, args.device, args.encoder_path)
        save_json(dict(text=TEXT, dataset_sha256=expected_hash, split_seed=SPLIT_SEED, sample_seed=SPLIT_SEED,
                       classifier_seed=0, encoder_revision=ENCODER_REVISION, device=args.device), out / 'protocol.json')


if __name__ == '__main__':
    main()
