"""Revision R1 (Reviewer 2, item 2.2): inter-rater agreement (Cohen's kappa) for the 300-group manual audit.

Inputs:
  1. Annotator 1 (default: annotation/manual_label_check.xlsx, sheet 'annotation'):
     - Final binary class = original `label` when `label_correct == 'yes'`,
       and the opposite class when `label_correct == 'no'`.
  2. Annotator 2 (xlsx file with columns:
     `№`, `ссылка`, `название`, `описание`,
     `это доставка готовой еды? (да / нет / непонятно)`, `комментарий`).
     - Matched to Annotator 1 strictly by numeric VK community ID parsed from the link.
     - `да` -> `delivery`, `нет` -> `other`, `непонятно` -> excluded from kappa/2x2 and counted separately.

Outputs (privacy-preserving split for a public repository):
  - Public (`--out-dir`, default results/jise/revision_r1/kappa/):
    aggregate metrics ONLY (kappa_summary.csv, confusion_2x2.csv, info.json, README.md).
    Contains NO community titles, descriptions, comments, links, or VK IDs.
  - Private (`--private-dir`, default _context/kappa_private/, excluded from git):
    disagreements.csv and unclear.csv with full community context for author review.

Usage:
  Real run (once Annotator 2 xlsx is available):
    PYTHONPATH=src .venv/bin/python -m jise.revision_r1_kappa --rater2 path/to/rater2.xlsx
  Synthetic verification (writes only to a temporary directory, never to results/):
    PYTHONPATH=src .venv/bin/python -m jise.revision_r1_kappa --self-test
"""
from __future__ import annotations

import argparse
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from jise.common import RES, ROOT, run_info, save_json

DEFAULT_RATER1 = ROOT / 'annotation' / 'manual_label_check.xlsx'
DEFAULT_OUT_DIR = RES / 'revision_r1' / 'kappa'
DEFAULT_PRIVATE_DIR = ROOT / '_context' / 'kappa_private'
DEFAULT_SEED = 20261020
DEFAULT_N_BOOT = 10_000

CLASSES = ('delivery', 'other')

# Regex to extract numeric VK community/group ID from a URL or bare ID
_VK_ID_RE = re.compile(r'(?:vk\.com/(?:club|public|event|id)?|^(?:club|public|event|id)?)(\d+)(?:[/?#\s]|$)', re.I)


def extract_vk_id(value: object) -> int:
    """Extract a numeric community ID from a VK link or integer."""
    if pd.isna(value):
        raise ValueError('Empty/NaN link encountered when extracting VK ID.')
    s = str(value).strip()
    m = _VK_ID_RE.search(s)
    if not m:
        raise ValueError(f'Could not extract numeric VK ID from link: {s!r}')
    return int(m.group(1))


def _norm_header(col: object) -> str:
    return re.sub(r'\s+', ' ', str(col).strip().lower().replace('ё', 'е'))


def _find_col(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    norm_map = {_norm_header(c): c for c in df.columns}
    for cand in candidates:
        nc = _norm_header(cand)
        if nc in norm_map:
            return norm_map[nc]
    # Fallback substring match for the Russian answer column
    for cand in candidates:
        nc = _norm_header(cand)
        for k, orig in norm_map.items():
            if nc in k:
                return orig
    if required:
        raise KeyError(f'Required column matching {candidates} not found. Available columns: {list(df.columns)}')
    return None


def load_rater1(path: Path, sheet: str = 'annotation') -> pd.DataFrame:
    """Load Annotator 1 spreadsheet and derive final binary label."""
    df = pd.read_excel(path, sheet_name=sheet)
    required = {'vk_id', 'link', 'label', 'label_correct'}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f'Annotator 1 file {path} missing columns: {sorted(missing)}')

    out = df.copy()
    out['vk_id_from_link'] = out['link'].map(extract_vk_id)
    vk_id_col = out['vk_id'].astype(int)
    if not (out['vk_id_from_link'] == vk_id_col).all():
        bad = out.loc[out['vk_id_from_link'] != vk_id_col, ['vk_id', 'link', 'vk_id_from_link']]
        raise ValueError(f'Annotator 1 vk_id does not match ID in link:\n{bad.head()}')
    if out['vk_id_from_link'].duplicated().any():
        dups = out.loc[out['vk_id_from_link'].duplicated(), 'vk_id_from_link'].tolist()
        raise ValueError(f'Duplicate VK IDs in Annotator 1 file: {dups[:10]}')

    orig = out['label'].astype(str).str.strip().str.lower()
    corr = out['label_correct'].astype(str).str.strip().str.lower()
    bad_orig = sorted(set(orig) - set(CLASSES))
    bad_corr = sorted(set(corr) - {'yes', 'no'})
    if bad_orig:
        raise ValueError(f'Unexpected label values in Annotator 1: {bad_orig}')
    if bad_corr:
        raise ValueError(f'Unexpected label_correct values in Annotator 1: {bad_corr}')

    r1 = np.where(
        corr == 'yes',
        orig,
        np.where(orig == 'delivery', 'other', 'delivery'),
    )
    return pd.DataFrame({
        'vk_id': out['vk_id_from_link'].astype(int),
        'n_r1': out['n'] if 'n' in out.columns else np.arange(1, len(out) + 1),
        'link_r1': out['link'].astype(str),
        'title_r1': out['title'].fillna('').astype(str) if 'title' in out.columns else '',
        'description_r1': out['description'].fillna('').astype(str) if 'description' in out.columns else '',
        'orig_label': orig,
        'label_correct_r1': corr,
        'rater1': r1,
        'comment_r1': out['comment'].fillna('').astype(str) if 'comment' in out.columns else '',
    })


def _parse_rater2_answer(value: object) -> str:
    if pd.isna(value):
        raise ValueError('Empty/NaN answer in Annotator 2 file.')
    s = re.sub(r'\s+', ' ', str(value).strip().lower().replace('ё', 'е'))
    if s == 'да':
        return 'delivery'
    if s == 'нет':
        return 'other'
    if s == 'непонятно':
        return 'unclear'
    raise ValueError(
        f'Unexpected Annotator 2 answer: {value!r} (expected да / нет / непонятно)'
    )


def load_rater2(path: Path, sheet: str | int = 0) -> pd.DataFrame:
    """Load Annotator 2 spreadsheet and map Russian answers to delivery/other/unclear."""
    df = pd.read_excel(path, sheet_name=sheet)
    c_link = _find_col(df, ['ссылка', 'link'])
    c_ans = _find_col(
        df,
        [
            'это доставка готовой еды? (да / нет / непонятно)',
            'это доставка готовой еды',
            'да / нет / непонятно',
        ],
    )
    c_num = _find_col(df, ['№', 'n', 'no'], required=False)
    c_title = _find_col(df, ['название', 'title'], required=False)
    c_desc = _find_col(df, ['описание', 'description'], required=False)
    c_comm = _find_col(df, ['комментарий', 'comment'], required=False)

    vk_ids = df[c_link].map(extract_vk_id)
    if vk_ids.duplicated().any():
        dups = vk_ids[vk_ids.duplicated()].tolist()
        raise ValueError(f'Duplicate VK IDs in Annotator 2 file: {dups[:10]}')

    answers = [_parse_rater2_answer(v) for v in df[c_ans]]
    return pd.DataFrame({
        'vk_id': vk_ids.astype(int),
        'n_r2': df[c_num] if c_num is not None else np.arange(1, len(df) + 1),
        'link_r2': df[c_link].astype(str),
        'title_r2': df[c_title].fillna('').astype(str) if c_title is not None else '',
        'description_r2': df[c_desc].fillna('').astype(str) if c_desc is not None else '',
        'rater2_raw': df[c_ans].astype(str),
        'rater2': answers,
        'comment_r2': df[c_comm].fillna('').astype(str) if c_comm is not None else '',
    })


def cohen_kappa_binary(y1: np.ndarray, y2: np.ndarray) -> float:
    """Exact binary Cohen's kappa for 0/1 arrays (handles degenerate p_e = 1 cleanly)."""
    n = len(y1)
    if n == 0:
        return float('nan')
    p_o = float(np.mean(y1 == y2))
    p1_pos = float(np.mean(y1 == 1))
    p2_pos = float(np.mean(y2 == 1))
    p_e = p1_pos * p2_pos + (1.0 - p1_pos) * (1.0 - p2_pos)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else float('nan')
    return (p_o - p_e) / (1.0 - p_e)


def evaluate_subset(
    df: pd.DataFrame,
    subset_name: str,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> tuple[dict, pd.DataFrame]:
    """Compute Cohen's kappa (with 95% bootstrap CI), percent agreement, 2x2 table, and unclear count."""
    n_total = int(len(df))
    n_unclear = int((df['rater2'] == 'unclear').sum())
    ev = df.loc[df['rater2'] != 'unclear'].copy()
    n_eval = int(len(ev))

    y1 = (ev['rater1'].values == 'delivery').astype(np.int8)
    y2 = (ev['rater2'].values == 'delivery').astype(np.int8)

    tp = int(np.sum((y1 == 1) & (y2 == 1)))  # both delivery
    fn = int(np.sum((y1 == 1) & (y2 == 0)))  # r1=delivery, r2=other
    fp = int(np.sum((y1 == 0) & (y2 == 1)))  # r1=other, r2=delivery
    tn = int(np.sum((y1 == 0) & (y2 == 0)))  # both other
    assert tp + fn + fp + tn == n_eval

    agree_n = tp + tn
    disagree_n = fp + fn
    pct_agree = float(agree_n / n_eval) if n_eval > 0 else float('nan')
    kappa = cohen_kappa_binary(y1, y2)

    # Cross-check against scikit-learn when non-degenerate
    if n_eval > 0 and not np.isnan(kappa):
        sk_k = float(cohen_kappa_score(y1, y2, labels=[1, 0]))
        if not np.isnan(sk_k) and abs(kappa - sk_k) > 1e-10:
            raise AssertionError(f'Kappa mismatch vs sklearn: {kappa} vs {sk_k}')

    # Vectorized nonparametric bootstrap for 95% percentile CIs
    if n_eval > 0 and n_boot > 0:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_eval, size=(n_boot, n_eval))
        b1 = y1[idx]
        b2 = y2[idx]
        po_b = np.mean(b1 == b2, axis=1)
        p1_b = np.mean(b1 == 1, axis=1)
        p2_b = np.mean(b2 == 1, axis=1)
        pe_b = p1_b * p2_b + (1.0 - p1_b) * (1.0 - p2_b)
        denom = 1.0 - pe_b
        valid = np.abs(denom) >= 1e-12
        k_b = np.full(n_boot, np.nan, dtype=float)
        k_b[valid] = (po_b[valid] - pe_b[valid]) / denom[valid]
        k_b[~valid & (np.abs(1.0 - po_b) < 1e-12)] = 1.0

        k_valid = k_b[np.isfinite(k_b)]
        n_valid_boot = int(len(k_valid))
        kappa_lo, kappa_hi = (
            (float(np.quantile(k_valid, 0.025)), float(np.quantile(k_valid, 0.975)))
            if n_valid_boot > 0
            else (float('nan'), float('nan'))
        )
        agree_lo = float(np.quantile(po_b, 0.025))
        agree_hi = float(np.quantile(po_b, 0.975))
    else:
        n_valid_boot = 0
        kappa_lo = kappa_hi = agree_lo = agree_hi = float('nan')

    summary = {
        'subset': subset_name,
        'n_matched': n_total,
        'n_unclear_excluded': n_unclear,
        'n_evaluated': n_eval,
        'n_agree': agree_n,
        'n_disagree': disagree_n,
        'percent_agreement': pct_agree,
        'percent_agreement_ci95_lo': agree_lo,
        'percent_agreement_ci95_hi': agree_hi,
        'cohen_kappa': kappa,
        'cohen_kappa_ci95_lo': kappa_lo,
        'cohen_kappa_ci95_hi': kappa_hi,
        'both_delivery': tp,
        'r1_delivery_r2_other': fn,
        'r1_other_r2_delivery': fp,
        'both_other': tn,
        'n_boot': n_boot,
        'n_valid_boot': n_valid_boot,
        'seed': seed,
    }

    cm = pd.DataFrame(
        [
            {'subset': subset_name, 'rater1': 'delivery', 'rater2_delivery': tp, 'rater2_other': fn, 'row_total': tp + fn},
            {'subset': subset_name, 'rater1': 'other', 'rater2_delivery': fp, 'rater2_other': tn, 'row_total': fp + tn},
        ]
    )
    return summary, cm


def run_analysis(
    rater1_path: Path,
    rater2_path: Path,
    out_dir: Path,
    private_dir: Path,
    rater1_sheet: str = 'annotation',
    rater2_sheet: str | int = 0,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    allow_private_in_results: bool = False,
) -> dict:
    """Run full inter-rater agreement analysis and write public/private outputs."""
    # Privacy guard: prevent writing text-bearing disagreements under results/
    if not allow_private_in_results:
        try:
            private_dir.resolve().relative_to(RES.resolve())
            raise ValueError(
                f'Refusing to write private outputs inside public results/ directory: {private_dir}. '
                f'Use a path outside results/ (default: {DEFAULT_PRIVATE_DIR}).'
            )
        except ValueError as exc:
            if 'Refusing to write private outputs' in str(exc):
                raise

    r1 = load_rater1(rater1_path, sheet=rater1_sheet)
    r2 = load_rater2(rater2_path, sheet=rater2_sheet)

    ids1 = set(r1['vk_id'])
    ids2 = set(r2['vk_id'])
    unmatched_r1 = sorted(ids1 - ids2)
    unmatched_r2 = sorted(ids2 - ids1)

    merged = r1.merge(r2, on='vk_id', how='inner', validate='one_to_one')
    if len(merged) == 0:
        raise RuntimeError('Zero communities matched between Annotator 1 and Annotator 2 by VK ID.')

    overall_sum, overall_cm = evaluate_subset(merged, 'all_matched', n_boot=n_boot, seed=seed)
    deliv_df = merged.loc[merged['orig_label'] == 'delivery']
    deliv_sum, deliv_cm = evaluate_subset(deliv_df, 'orig_label_delivery_150', n_boot=n_boot, seed=seed + 1)

    summary_df = pd.DataFrame([overall_sum, deliv_sum])
    cm_df = pd.concat([overall_cm, deliv_cm], ignore_index=True)

    # Public outputs (aggregate only — zero community text, links, comments, or IDs)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_dir / 'kappa_summary.csv', index=False)
    cm_df.to_csv(out_dir / 'confusion_2x2.csv', index=False)

    meta = run_info({
        'n_rater1': int(len(r1)),
        'n_rater2': int(len(r2)),
        'n_matched': int(len(merged)),
        'n_unmatched_in_r1': int(len(unmatched_r1)),
        'n_unmatched_in_r2': int(len(unmatched_r2)),
        'n_boot': int(n_boot),
        'seed': int(seed),
        'overall': overall_sum,
        'orig_label_delivery': deliv_sum,
    })
    save_json(meta, out_dir / 'info.json')

    # Private outputs (disagreements & unclear rows with full text/comments for authors)
    private_dir.mkdir(parents=True, exist_ok=True)
    private_cols = [
        'vk_id', 'n_r1', 'n_r2', 'link_r1', 'orig_label', 'label_correct_r1',
        'rater1', 'rater2', 'rater2_raw', 'title_r1', 'description_r1',
        'comment_r1', 'comment_r2',
    ]
    disagree_df = merged.loc[(merged['rater2'] != 'unclear') & (merged['rater1'] != merged['rater2']), private_cols]
    unclear_df = merged.loc[merged['rater2'] == 'unclear', private_cols]
    disagree_df.to_csv(private_dir / 'disagreements.csv', index=False)
    unclear_df.to_csv(private_dir / 'unclear.csv', index=False)

    # Public English README with aggregate tables only
    md_sum = pd.DataFrame([
        {
            'Subset': r['subset'],
            'Matched': r['n_matched'],
            'Unclear (excluded)': r['n_unclear_excluded'],
            'Evaluated': r['n_evaluated'],
            'Agreement': f"{r['n_agree']}/{r['n_evaluated']} ({100*r['percent_agreement']:.1f}%, 95% CI [{100*r['percent_agreement_ci95_lo']:.1f}%, {100*r['percent_agreement_ci95_hi']:.1f}%])",
            'Cohen kappa (95% CI)': f"{r['cohen_kappa']:.3f} [{r['cohen_kappa_ci95_lo']:.3f}, {r['cohen_kappa_ci95_hi']:.3f}]",
        }
        for r in [overall_sum, deliv_sum]
    ])
    readme = f'''# Inter-Rater Agreement for the Manual Audit (Revision R1, Item 1.7 / Reviewer 2 Item 2.2)

## Summary (Aggregate Public Output)
- Matching: by numeric VK community ID extracted from the community URL (`{len(merged)}` matched; `{len(unmatched_r1)}` unmatched in Annotator 1; `{len(unmatched_r2)}` unmatched in Annotator 2).
- Excluded items: Annotator 2 `unclear` (`непонятно`) items are excluded from Cohen's kappa and the 2×2 tables and reported separately.
- Uncertainty: 95% percentile bootstrap confidence intervals (`n_boot = {n_boot:,}`, fixed `seed = {seed}`).

### Agreement Metrics

{md_sum.to_markdown(index=False)}

### 2×2 Contingency Tables (`rater1` rows × `rater2` columns)

{cm_df.to_markdown(index=False)}

## Privacy Notice
- Public files in this directory (`kappa_summary.csv`, `confusion_2x2.csv`, `info.json`, `README.md`) contain **aggregate counts and statistics only**.
- Per-community disagreements (`{len(disagree_df)}` rows) and unclear items (`{len(unclear_df)}` rows) were written outside the public tree to `{private_dir}` and must **not** be committed to the public repository.
'''
    (out_dir / 'README.md').write_text(readme, encoding='utf-8')

    return {
        'summary': summary_df,
        'confusion_2x2': cm_df,
        'n_disagree': int(len(disagree_df)),
        'n_unclear': int(len(unclear_df)),
        'meta': meta,
    }


def run_self_test(rater1_path: Path = DEFAULT_RATER1) -> None:
    """Verify revision_r1_kappa.py on a synthetic Annotator 2 spreadsheet in a temporary directory.

    Uses real Annotator 1 IDs/labels from annotation/manual_label_check.xlsx and constructs
    deterministic synthetic Annotator 2 responses with known disagreements, unclear items,
    shuffled rows, and varied VK URL formats. Writes NOTHING into results/ or _context/.
    """
    r1 = load_rater1(rater1_path)
    assert len(r1) == 300, f'Expected 300 rows in Annotator 1, got {len(r1)}'
    assert int((r1['orig_label'] == 'delivery').sum()) == 150
    assert int((r1['orig_label'] == 'other').sum()) == 150

    # Construct deterministic synthetic Annotator 2 responses:
    # - Among orig_label == 'delivery' (150 rows):
    #     * first 4 rows -> 'непонятно' (unclear)
    #     * next 6 rows  -> flipped relative to rater1 (disagreements)
    #     * remaining 140 rows -> agree with rater1
    # - Among orig_label == 'other' (150 rows):
    #     * first 2 rows -> 'непонятно' (unclear)
    #     * next 3 rows  -> flipped relative to rater1 (disagreements)
    #     * remaining 145 rows -> agree with rater1
    syn_ans = []
    deliv_pos = 0
    other_pos = 0
    for row in r1.itertuples(index=False):
        if row.orig_label == 'delivery':
            k = deliv_pos
            deliv_pos += 1
            if k < 4:
                ans = 'непонятно'
            elif k < 10:
                ans = 'нет' if row.rater1 == 'delivery' else 'да'
            else:
                ans = 'да' if row.rater1 == 'delivery' else 'нет'
        else:
            k = other_pos
            other_pos += 1
            if k < 2:
                ans = 'непонятно'
            elif k < 5:
                ans = 'нет' if row.rater1 == 'delivery' else 'да'
            else:
                ans = 'да' if row.rater1 == 'delivery' else 'нет'
        syn_ans.append(ans)

    # Vary VK URL formats and shuffle row order to verify ID-based matching
    links_varied = []
    for i, vid in enumerate(r1['vk_id'].tolist()):
        if i % 3 == 0:
            links_varied.append(f'https://vk.com/club{vid}')
        elif i % 3 == 1:
            links_varied.append(f'http://vk.com/public{vid}/')
        else:
            links_varied.append(f'https://vk.com/club{vid}?from=audit')

    r2_df = pd.DataFrame({
        '№': np.arange(1, len(r1) + 1),
        'ссылка': links_varied,
        'название': [f'Synthetic title {i}' for i in range(len(r1))],
        'описание': [f'Synthetic description {i}' for i in range(len(r1))],
        'это доставка готовой еды? (да / нет / непонятно)': syn_ans,
        'комментарий': [f'Synthetic comment {i}' for i in range(len(r1))],
    })
    # Deterministic shuffle
    r2_df = r2_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    with tempfile.TemporaryDirectory(prefix='jise_kappa_selftest_') as tmp:
        tmp_p = Path(tmp)
        r2_xlsx = tmp_p / 'synthetic_rater2.xlsx'
        pub_dir = tmp_p / 'public_out'
        priv_dir = tmp_p / 'private_out'
        r2_df.to_excel(r2_xlsx, index=False)

        res = run_analysis(
            rater1_path=rater1_path,
            rater2_path=r2_xlsx,
            out_dir=pub_dir,
            private_dir=priv_dir,
            n_boot=2_000,
            seed=DEFAULT_SEED,
        )
        s = res['summary'].set_index('subset')
        ov = s.loc['all_matched']
        dl = s.loc['orig_label_delivery_150']

        assert ov['n_matched'] == 300
        assert ov['n_unclear_excluded'] == 6
        assert ov['n_evaluated'] == 294
        assert ov['n_agree'] == 285
        assert ov['n_disagree'] == 9
        assert abs(ov['percent_agreement'] - 285 / 294) < 1e-12
        assert ov['cohen_kappa_ci95_lo'] <= ov['cohen_kappa'] <= ov['cohen_kappa_ci95_hi']

        assert dl['n_matched'] == 150
        assert dl['n_unclear_excluded'] == 4
        assert dl['n_evaluated'] == 146
        assert dl['n_agree'] == 140
        assert dl['n_disagree'] == 6
        assert abs(dl['percent_agreement'] - 140 / 146) < 1e-12
        assert dl['cohen_kappa_ci95_lo'] <= dl['cohen_kappa'] <= dl['cohen_kappa_ci95_hi']

        assert res['n_disagree'] == 9
        assert res['n_unclear'] == 6
        assert (priv_dir / 'disagreements.csv').exists()
        assert (priv_dir / 'unclear.csv').exists()

        # Privacy assertion: public outputs must not contain synthetic community text or VK URLs
        for pub_file in pub_dir.glob('*'):
            txt = pub_file.read_text(encoding='utf-8')
            assert 'Synthetic title' not in txt, f'Private title leaked into {pub_file.name}'
            assert 'Synthetic description' not in txt, f'Private description leaked into {pub_file.name}'
            assert 'Synthetic comment' not in txt, f'Private comment leaked into {pub_file.name}'
            assert 'vk.com/' not in txt, f'VK URL leaked into {pub_file.name}'

        # Privacy guard assertion: writing private outputs under results/ must raise ValueError
        try:
            run_analysis(
                rater1_path=rater1_path,
                rater2_path=r2_xlsx,
                out_dir=pub_dir,
                private_dir=RES / 'revision_r1' / 'kappa' / 'private_should_fail',
                n_boot=100,
            )
            raise AssertionError('Expected ValueError when private_dir is under results/')
        except ValueError:
            pass

        print('[SYNTHETIC SELF-TEST PASSED — NOT REAL ANNOTATOR RESULTS]')
        print(
            f"  all_matched: n={int(ov['n_matched'])}, unclear={int(ov['n_unclear_excluded'])}, "
            f"eval={int(ov['n_evaluated'])}, agree={int(ov['n_agree'])}/{int(ov['n_evaluated'])} "
            f"({100*ov['percent_agreement']:.2f}%), kappa={ov['cohen_kappa']:.4f} "
            f"[{ov['cohen_kappa_ci95_lo']:.4f}, {ov['cohen_kappa_ci95_hi']:.4f}]"
        )
        print(
            f"  orig_label_delivery_150: n={int(dl['n_matched'])}, unclear={int(dl['n_unclear_excluded'])}, "
            f"eval={int(dl['n_evaluated'])}, agree={int(dl['n_agree'])}/{int(dl['n_evaluated'])} "
            f"({100*dl['percent_agreement']:.2f}%), kappa={dl['cohen_kappa']:.4f} "
            f"[{dl['cohen_kappa_ci95_lo']:.4f}, {dl['cohen_kappa_ci95_hi']:.4f}]"
        )
        print('  privacy checks: public files clean, results/ guard active, disagreements/unclear written to private_dir only.')


def main() -> None:
    ap = argparse.ArgumentParser(
        description='Compute inter-rater Cohen kappa and agreement for the 300-group manual audit (Revision R1, 1.7).'
    )
    ap.add_argument('--rater1', type=Path, default=DEFAULT_RATER1, help='Annotator 1 xlsx (manual_label_check.xlsx)')
    ap.add_argument('--rater1-sheet', default='annotation', help='Sheet name in Annotator 1 xlsx')
    ap.add_argument('--rater2', type=Path, default=None, help='Annotator 2 xlsx file')
    ap.add_argument('--rater2-sheet', default=0, help='Sheet index or name in Annotator 2 xlsx (default: 0)')
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR, help='Public output directory (aggregate stats only)')
    ap.add_argument('--private-dir', type=Path, default=DEFAULT_PRIVATE_DIR, help='Private output directory for disagreements/unclear (outside git)')
    ap.add_argument('--n-boot', type=int, default=DEFAULT_N_BOOT, help='Bootstrap resamples for 95%% CIs')
    ap.add_argument('--seed', type=int, default=DEFAULT_SEED, help='Bootstrap RNG seed')
    ap.add_argument('--self-test', action='store_true', help='Run synthetic verification in a temp dir (writes nothing to results/)')
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.rater1)
        return
    if args.rater2 is None:
        ap.error('Provide --rater2 <path/to/rater2.xlsx>, or run with --self-test for synthetic verification.')
    sheet2 = int(args.rater2_sheet) if str(args.rater2_sheet).isdigit() else args.rater2_sheet
    res = run_analysis(
        rater1_path=args.rater1,
        rater2_path=args.rater2,
        out_dir=args.out_dir,
        private_dir=args.private_dir,
        rater1_sheet=args.rater1_sheet,
        rater2_sheet=sheet2,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print(f'Wrote public aggregate outputs to {args.out_dir}')
    print(f'Wrote private disagreements ({res["n_disagree"]}) and unclear ({res["n_unclear"]}) to {args.private_dir}')
    print(res['summary'][['subset', 'n_matched', 'n_unclear_excluded', 'n_evaluated', 'percent_agreement', 'cohen_kappa', 'cohen_kappa_ci95_lo', 'cohen_kappa_ci95_hi']].to_markdown(index=False))


if __name__ == '__main__':
    main()
