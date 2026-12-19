"""Revision R1 (Reviewer 2, item 4.4): 15-bin reliability diagram aligned with ECE.

In paper_figures.py, Fig. 3 called reliability_bins(P, y, 10) with an n >= 20 filter
(leaving 5 populated bins in (0.5, 1.0] for binary top-label confidence), while ECE
in metrics.py and the legend used n_bins=15 over [0, 1] (7 empty bins below 0.5 and
up to 8 populated bins in (7/15, 1.0]).

This script:
1. Computes the exact 15-bin reliability table for the four Fig. 3 models before and
   after temperature scaling (omitting empty bins from plotting, keeping all n > 0 bins).
   For Qwen3-8B (4-shot), post-calibration applies the leakage-free per-fold T_fixed
   values from results/jise/revision_r1/calibration/calibration_by_fold.csv to the saved
   test-fold p1 predictions identically to revision_r1_llm_calibration.py.
2. Validates the full calibration_by_fold.csv table, reproduces per-fold ECE to machine
   precision, and verifies that the pooled bin-level weighted |accuracy - confidence|
   sums exactly to ece(P, y, 15).
3. Generates a revised 15-bin reliability figure (PDF + 300 dpi PNG) where marker area
   scales with bin sample count n, with a sample-size legend.

Outputs: results/jise/revision_r1/reliability/.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from jise.common import N_FOLDS, RES, load_groups, group_folds, run_info, save_json
from jise.label_check import oof_p1
from jise.metrics import apply_temperature, ece, reliability_bins
from jise.paper_figures import INK, MUTED, GRID, SERIES, calibrated
from jise.revision_r1_llm_calibration import load_saved_fold, p1_to_logits

OUT = RES / 'revision_r1' / 'reliability'
CAL_BY_FOLD_PATH = RES / 'revision_r1' / 'calibration' / 'calibration_by_fold.csv'
N_BINS = 15
PICK = [SERIES[0], SERIES[1], SERIES[3], SERIES[5]]

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7, 'axes.edgecolor': MUTED,
    'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'text.color': INK,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False,
    'axes.spines.right': False, 'lines.linewidth': 1.4, 'pdf.fonttype': 42, 'savefig.bbox': 'tight',
})


def marker_area(n):
    """Smooth log-scaled marker area (pt^2) so n in [10, 11000] is legible without overlap.

    Maps n=10 -> ~14 pt^2, n=100 -> ~34 pt^2, n=1000 -> ~62 pt^2, n=10000 -> ~98 pt^2.
    """
    arr = np.asarray(n, dtype=float)
    return 10.0 + 22.0 * (np.log10(np.maximum(arr, 1.0)) ** 1.4)


def load_and_validate_calibration_table(cal_path=CAL_BY_FOLD_PATH):
    """Load and strictly validate results/jise/revision_r1/calibration/calibration_by_fold.csv."""
    if not cal_path.exists():
        raise FileNotFoundError(f'Missing calibration table: {cal_path}')
    df = pd.read_csv(cal_path)
    required_cols = {
        'model', 'fold', 'n_test', 'T_fixed', 'ece_before', 'ece_after_fixed', 'status',
    }
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f'{cal_path}: missing required columns: {sorted(missing_cols)}')
    if df.empty:
        raise ValueError(f'{cal_path}: calibration table is empty')
    if df.duplicated(subset=['model', 'fold']).any():
        raise ValueError(f'{cal_path}: duplicate (model, fold) rows found')

    expected_folds = list(range(N_FOLDS))
    for model_name, grp in df.groupby('model', sort=True):
        folds_present = sorted(int(x) for x in grp['fold'].tolist())
        if folds_present != expected_folds:
            raise ValueError(f'{cal_path}: {model_name} has folds {folds_present}, expected {expected_folds}')
        if not (grp['status'] == 'done').all():
            bad = grp.loc[grp['status'] != 'done', ['fold', 'status']].to_dict('records')
            raise ValueError(f'{cal_path}: {model_name} has non-done folds: {bad}')
        for col in ('T_fixed', 'ece_before', 'ece_after_fixed'):
            vals = np.asarray(pd.to_numeric(grp[col], errors='coerce'), dtype=float)
            if not np.all(np.isfinite(vals)):
                raise ValueError(f'{cal_path}: {model_name} has non-finite values in {col}')
        t_vals = np.asarray(pd.to_numeric(grp['T_fixed'], errors='coerce'), dtype=float)
        if not np.all(t_vals > 0.0):
            raise ValueError(f'{cal_path}: {model_name} has non-positive T_fixed')
    return df


def calibrated_llm_fixed(tag, g, y, fold, cal_df):
    """Apply per-fold T_fixed from calibration_by_fold.csv to saved test-fold p1 predictions.

    Replicates revision_r1_llm_calibration.py exactly (p1_to_logits + apply_temperature)
    and verifies per-fold before/after ECE against calibration_by_fold.csv.
    """
    sub = cal_df[cal_df['model'] == tag].sort_values('fold')
    if len(sub) != N_FOLDS or sub['fold'].astype(int).tolist() != list(range(N_FOLDS)):
        raise ValueError(f'Calibration table does not contain all {N_FOLDS} folds for {tag}')

    out_p1 = np.full(len(g), np.nan, dtype=float)
    fold_records = []
    for row in sub.itertuples(index=False):
        k = int(row.fold)
        te = np.where(fold == k)[0]
        if int(row.n_test) != len(te):
            raise ValueError(f'{tag} fold {k}: n_test={row.n_test} != len(te)={len(te)}')
        saved = load_saved_fold(tag, k)
        if not np.array_equal(saved['te_idx'], te):
            raise ValueError(f'{tag} fold {k}: saved te_idx mismatch with group_folds')

        L_te = p1_to_logits(saved['p1'])
        y_te = y[te]

        p_before = apply_temperature(L_te, 1.0)
        ece_before_fold = float(ece(p_before, y_te, n_bins=N_BINS))
        if not np.isclose(ece_before_fold, float(row.ece_before), atol=1e-12):
            raise ValueError(
                f'{tag} fold {k}: ece_before mismatch ({ece_before_fold} vs {row.ece_before})'
            )

        T_fixed = float(row.T_fixed)
        p_after = apply_temperature(L_te, T_fixed)
        ece_after_fold = float(ece(p_after, y_te, n_bins=N_BINS))
        if not np.isclose(ece_after_fold, float(row.ece_after_fixed), atol=1e-12):
            raise ValueError(
                f'{tag} fold {k}: ece_after_fixed mismatch ({ece_after_fold} vs {row.ece_after_fixed})'
            )

        out_p1[te] = p_after[:, 1]
        fold_records.append({
            'fold': k,
            'n_test': int(len(te)),
            'T_fixed': T_fixed,
            'ece_before': ece_before_fold,
            'ece_after_fixed': ece_after_fold,
        })

    if not np.all(np.isfinite(out_p1)):
        raise ValueError(f'{tag}: calibrated OOF p1 contains non-finite values')
    return out_p1, fold_records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = load_groups('title_desc_masked')
    y = g['label'].values
    n_all = len(g)
    fold = group_folds(g)

    cal_df = load_and_validate_calibration_table(CAL_BY_FOLD_PATH)

    probs_raw = {lab: oof_p1(spec[0], spec[1], spec[2], n_all) for lab, spec, *_ in PICK}
    probs_cal = {}
    llm_fold_records = {}
    for lab, spec, *_ in PICK:
        if spec[0] == 'llm':
            p1_cal, fold_recs = calibrated_llm_fixed(spec[1], g, y, fold, cal_df)
            probs_cal[lab] = p1_cal
            llm_fold_records[lab] = fold_recs
        else:
            probs_cal[lab] = calibrated(probs_raw[lab], spec[0], spec[1], spec[2], g, y, fold)

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2), sharey=True)
    bin_rows = []
    summary_rows = []

    for ax, title, is_cal in [
        (axes[0], 'Before calibration (15 equal-width bins)', False),
        (axes[1], 'After temperature scaling (15 equal-width bins)', True),
    ]:
        ax.plot([0.5, 1.0], [0.5, 1.0], color=MUTED, lw=0.8, ls='--', zorder=1)
        model_handles = []
        for lab, spec, col, ls, mk in PICK:
            p1 = probs_cal[lab] if is_cal else probs_raw[lab]
            P = np.stack([1.0 - p1, p1], axis=1)
            ece15 = float(ece(P, y, n_bins=N_BINS))
            ece10 = float(ece(P, y, n_bins=10))
            fold_eces = [
                float(ece(P[fold == k], y[fold == k], n_bins=N_BINS))
                for k in range(N_FOLDS)
            ]
            ece15_fold_mean = float(np.mean(fold_eces))
            ece15_fold_std = float(np.std(fold_eces, ddof=1))

            if is_cal and lab in llm_fold_records:
                for k, rec in enumerate(llm_fold_records[lab]):
                    assert np.isclose(fold_eces[k], rec['ece_after_fixed'], atol=1e-12), (
                        lab, k, fold_eces[k], rec['ece_after_fixed'],
                    )

            all_bins = reliability_bins(P, y, n_bins=N_BINS)

            nonempty = [(idx + 1, *r) for idx, r in enumerate(all_bins) if r[2] > 0]
            total_n = sum(r[3] for r in nonempty)
            assert total_n == n_all, f'{lab} cal={is_cal}: sum(n)={total_n} != {n_all}'

            xs = [r[5] for r in nonempty]
            ys = [r[4] for r in nonempty]
            ns = [r[3] for r in nonempty]
            sizes = marker_area(ns)

            ax.plot(xs, ys, color=col, ls=ls, lw=1.2, alpha=0.85, zorder=2)
            ax.scatter(xs, ys, s=sizes, color=col, marker=mk, edgecolors='white', linewidths=0.5,
                       zorder=3)
            model_handles.append(Line2D(
                [0], [0], color=col, ls=ls, lw=1.3, marker=mk, markersize=4.8,
                markerfacecolor=col, markeredgecolor='white', markeredgewidth=0.4,
                label=f'{lab} (ECE {ece15:.3f})',
            ))

            ece_check = 0.0
            for b_idx, lo, hi, cnt, acc, conf in nonempty:
                share = cnt / n_all
                gap = abs(acc - conf)
                contrib = share * gap
                ece_check += contrib
                bin_rows.append({
                    'model': lab,
                    'calibrated': is_cal,
                    'bin_index': b_idx,
                    'bin_lo': lo,
                    'bin_hi': hi,
                    'n': cnt,
                    'share': share,
                    'accuracy': acc,
                    'confidence': conf,
                    'abs_gap': gap,
                    'ece_contribution': contrib,
                    'ece_15bins_pooled': ece15,
                })
            assert np.isclose(ece_check, ece15, atol=1e-12), (ece_check, ece15)
            summary_rows.append({
                'model': lab,
                'calibrated': is_cal,
                'n_nonempty_bins_15': len(nonempty),
                'min_bin_n': int(min(ns)),
                'max_bin_n': int(max(ns)),
                'total_n': int(total_n),
                'ece_15bins_pooled': ece15,
                'ece_from_bins_check': ece_check,
                'ece_10bins_pooled': ece10,
                'ece_15bins_fold_mean': ece15_fold_mean,
                'ece_15bins_fold_std': ece15_fold_std,
            })

        ax.set_title(title)
        ax.set_xlim(0.48, 1.025)
        ax.set_ylim(0.30, 1.035)
        ax.set_xlabel('Mean predicted confidence')
        ax.legend(handles=model_handles, loc='upper center', bbox_to_anchor=(0.5, -0.20),
                  frameon=False, ncol=1, handlelength=2.4)

    axes[0].set_ylabel('Observed accuracy')

    # Add a shared marker-size legend below the panels
    ref_counts = [25, 250, 2500, 10000]
    size_handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=MUTED, markeredgecolor='white',
               markeredgewidth=0.5, markersize=float(np.sqrt(marker_area(c))), label=f'n = {c:,}')
        for c in ref_counts
    ]
    fig.legend(handles=size_handles, title='Bin sample count (point size)', title_fontsize=7,
               loc='lower center', bbox_to_anchor=(0.5, -0.42), ncol=len(ref_counts), frameon=False)

    fig.savefig(OUT / 'fig_reliability_15bins.png', dpi=300)
    fig.savefig(OUT / 'fig_reliability_15bins.pdf')
    plt.close(fig)

    df_bins = pd.DataFrame(bin_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_bins.to_csv(OUT / 'reliability_bins_15.csv', index=False)
    df_sum.to_csv(OUT / 'reliability_summary.csv', index=False)

    # Concise English README.md
    sum_disp = df_sum.copy()
    sum_disp['Stage'] = np.where(sum_disp['calibrated'], 'After TS', 'Before TS')
    sum_disp['ECE (15 bins, 5-fold mean ± SD)'] = [
        f'{m:.4f} ± {s:.4f}'
        for m, s in zip(sum_disp['ece_15bins_fold_mean'], sum_disp['ece_15bins_fold_std'])
    ]
    sum_disp = sum_disp[['model', 'Stage', 'n_nonempty_bins_15', 'min_bin_n', 'max_bin_n',
                         'ece_15bins_pooled', 'ECE (15 bins, 5-fold mean ± SD)', 'ece_10bins_pooled']]
    sum_disp.columns = ['Model', 'Stage', 'Non-empty bins (of 15)', 'Min bin n', 'Max bin n',
                        'ECE (15 bins, pooled)', 'ECE (15 bins, 5-fold mean ± SD)',
                        'ECE (10 bins, pooled)']

    qwen_label = 'Qwen3-8B, 4-shot'
    qwen_recs = llm_fold_records[qwen_label]
    qwen_before_row = df_sum[(df_sum['model'] == qwen_label) & (~df_sum['calibrated'])].iloc[0]
    qwen_after_row = df_sum[(df_sum['model'] == qwen_label) & (df_sum['calibrated'])].iloc[0]
    qwen_fold_rows = [
        {
            'Fold': str(r['fold']),
            'n_test': f"{r['n_test']:,}",
            'T_fixed': f"{r['T_fixed']:.4f}",
            'ECE before (15 bins)': f"{r['ece_before']:.4f}",
            'ECE after fixed TS (15 bins)': f"{r['ece_after_fixed']:.4f}",
        }
        for r in qwen_recs
    ]
    t_vals = [r['T_fixed'] for r in qwen_recs]
    qwen_fold_rows.append({
        'Fold': '5-fold mean ± SD',
        'n_test': f'{n_all:,} total',
        'T_fixed': f'{np.mean(t_vals):.4f} ± {np.std(t_vals, ddof=1):.4f}',
        'ECE before (15 bins)': (
            f"{qwen_before_row['ece_15bins_fold_mean']:.4f} ± {qwen_before_row['ece_15bins_fold_std']:.4f}"
        ),
        'ECE after fixed TS (15 bins)': (
            f"{qwen_after_row['ece_15bins_fold_mean']:.4f} ± {qwen_after_row['ece_15bins_fold_std']:.4f}"
        ),
    })
    qwen_fold_rows.append({
        'Fold': 'Pooled OOF (all folds)',
        'n_test': f'{n_all:,}',
        'T_fixed': 'per-fold',
        'ECE before (15 bins)': f"{qwen_before_row['ece_15bins_pooled']:.4f}",
        'ECE after fixed TS (15 bins)': f"{qwen_after_row['ece_15bins_pooled']:.4f}",
    })
    df_qwen_folds = pd.DataFrame(qwen_fold_rows)

    md = f"""# Reliability Diagrams: 15-Bin Alignment (Revision R1, Item 1.5 / Reviewer 2 item 4.4)

## Cause of the Discrepancy in Submitted Fig. 3
- In `src/jise/metrics.py`, `ece(p, y, n_bins=15)` computes top-label ECE over **15 equal-width bins on `[0, 1]`** (bin width `1/15 = 0.0667`).
- In `src/jise/paper_figures.py` (line 127), Fig. 3 called `reliability_bins(P, y, 10)` (10 equal-width bins on `[0, 1]`, bin width `0.10`) with an `n >= 20` display filter, while computing the legend ECE with the default `n_bins=15`.
- Because binary top-label confidence `max(P(1), 1 - P(1))` lies in `[0.5, 1.0]`, 10 equal-width bins on `[0, 1]` leave 5 empty bins in `[0, 0.5]` and **5 populated bins** in `(0.5, 1.0]` (`(0.5, 0.6]` through `(0.9, 1.0]`).

## Revised 15-Bin Reliability Diagram
- Uses the exact same **15 equal-width bins on `[0, 1]`** as `ece(P, y, n_bins=15)` (`7` empty bins in `[0, 7/15]` are not plotted; all `8` non-empty bins in `(7/15, 1.0]` are plotted with no `n >= 20` filter).
- Marker area scales smoothly with bin sample count `n` (`10 + 22 * log10(n)^1.4` pt^2, with a size legend for `n = 25, 250, 2,500, 10,000`).
- For every model and stage, `sum(n) == 11,612` and `sum((n / N) * |accuracy - confidence|) == ece(P, y, 15)` to machine precision (`atol=1e-12`, asserted in code).
- `Qwen3-8B, 4-shot` after temperature scaling uses the leakage-free per-fold temperatures `T_fixed` from `results/jise/revision_r1/calibration/calibration_by_fold.csv` (Reviewer 2 item 4.1), applied to the saved test-fold `p1` predictions via `p1_to_logits` and `apply_temperature` identically to `src/jise/revision_r1_llm_calibration.py`. Every fold reproduces `ece_after_fixed` from `calibration_by_fold.csv` to machine precision (`atol=1e-12`).

## Pooled vs. 5-Fold Mean ECE
- **Pooled ECE** (`ECE (15 bins, pooled)`, shown in the figure legend and `reliability_bins_15.csv`) is computed once over all `N = 11,612` concatenated out-of-fold predictions.
- **5-fold mean ± SD ECE** (`ECE (15 bins, 5-fold mean ± SD)`) is computed separately on each outer test fold and averaged across the 5 folds (matching `results/jise/revision_r1/calibration/calibration_summary.csv`).
- Pooled ECE is typically lower than the 5-fold mean because signed bin-level calibration errors (`accuracy - confidence`) can partially cancel across folds when pooled, whereas per-fold ECE takes the absolute value within each fold before averaging.

## Summary Table

{sum_disp.to_markdown(index=False, floatfmt='.4f')}

## Qwen3-8B, 4-shot Per-Fold Verification (Leakage-Free `T_fixed`)

{df_qwen_folds.to_markdown(index=False)}

## Output Files
- `fig_reliability_15bins.png` (300 dpi) and `fig_reliability_15bins.pdf`: revised 15-bin reliability diagram.
- `reliability_bins_15.csv`: complete non-empty bin table (bin bounds, `n`, share, observed accuracy, mean confidence, `|gap|`, ECE contribution).
- `reliability_summary.csv`: per-model summary before and after temperature scaling (pooled and 5-fold mean ± SD ECE).
- `info.json`: software/environment metadata and per-fold `T_fixed` verification.
"""
    with open(OUT / 'README.md', 'w', encoding='utf-8') as f:
        f.write(md)

    save_json(
        run_info({
            'n_bins': N_BINS,
            'empty_bins_omitted': True,
            'min_bin_filter': None,
            'n_total': n_all,
            'models': [lab for lab, *_ in PICK],
            'ece_bin_sum_verified': True,
            'llm_calibration_source': 'results/jise/revision_r1/calibration/calibration_by_fold.csv',
            'llm_calibration_verified': True,
            'qwen3_8b_4shot_fixed_by_fold': qwen_recs,
        }),
        OUT / 'info.json',
    )
    print(md)


if __name__ == '__main__':
    main()
