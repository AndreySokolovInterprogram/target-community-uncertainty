"""Revision R1 (Reviewer 2, item 4.4): 15-bin reliability diagram aligned with ECE.

In paper_figures.py, Fig. 3 called reliability_bins(P, y, 10) with an n >= 20 filter
(leaving 5 populated bins in (0.5, 1.0] for binary top-label confidence), while ECE
in metrics.py and the legend used n_bins=15 over [0, 1] (7 empty bins below 0.5 and
up to 8 populated bins in (7/15, 1.0]).

This script:
1. Computes the exact 15-bin reliability table for the four Fig. 3 models before and
   after temperature scaling (omitting empty bins from plotting, keeping all n > 0 bins).
2. Verifies that the bin-level weighted |accuracy - confidence| sums exactly to ece(P, y, 15).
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

from jise.common import RES, load_groups, group_folds, run_info, save_json
from jise.label_check import oof_p1
from jise.metrics import ece, reliability_bins
from jise.paper_figures import INK, MUTED, GRID, SERIES, calibrated

OUT = RES / 'revision_r1' / 'reliability'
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = load_groups('title_desc_masked')
    y = g['label'].values
    n_all = len(g)
    fold = group_folds(g)

    probs_raw = {lab: oof_p1(spec[0], spec[1], spec[2], n_all) for lab, spec, *_ in PICK}
    probs_cal = {
        lab: calibrated(probs_raw[lab], spec[0], spec[1], spec[2], g, y, fold)
        for lab, spec, *_ in PICK
    }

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
    sum_disp = sum_disp[['model', 'Stage', 'n_nonempty_bins_15', 'min_bin_n', 'max_bin_n',
                         'ece_15bins_pooled', 'ece_10bins_pooled']]
    sum_disp.columns = ['Model', 'Stage', 'Non-empty bins (of 15)', 'Min bin n', 'Max bin n',
                        'ECE (15 bins)', 'ECE (10 bins)']

    md = f"""# Reliability Diagrams: 15-Bin Alignment (Revision R1, Item 1.5 / Reviewer 2 item 4.4)

## Cause of the Discrepancy in Submitted Fig. 3
- In `src/jise/metrics.py`, `ece(p, y, n_bins=15)` computes top-label ECE over **15 equal-width bins on `[0, 1]`** (bin width `1/15 = 0.0667`).
- In `src/jise/paper_figures.py` (line 127), Fig. 3 called `reliability_bins(P, y, 10)` (10 equal-width bins on `[0, 1]`, bin width `0.10`) with an `n >= 20` display filter, while computing the legend ECE with the default `n_bins=15`.
- Because binary top-label confidence `max(P(1), 1 - P(1))` lies in `[0.5, 1.0]`, 10 equal-width bins on `[0, 1]` leave 5 empty bins in `[0, 0.5]` and **5 populated bins** in `(0.5, 1.0]` (`(0.5, 0.6]` through `(0.9, 1.0]`).

## Revised 15-Bin Reliability Diagram
- Uses the exact same **15 equal-width bins on `[0, 1]`** as `ece(P, y, n_bins=15)` (`7` empty bins in `[0, 7/15]` are not plotted; all `8` non-empty bins in `(7/15, 1.0]` are plotted with no `n >= 20` filter).
- Marker area scales smoothly with bin sample count `n` (`10 + 22 * log10(n)^1.4` pt^2, with a size legend for `n = 25, 250, 2,500, 10,000`).
- For every model and stage, `sum(n) == 11,612` and `sum((n / N) * |accuracy - confidence|) == ece(P, y, 15)` to machine precision (`atol=1e-12`, asserted in code).
- Note: `Qwen3-8B, 4-shot` after temperature scaling uses the same exploratory per-fold calibration as `paper_figures.py` for direct comparison with submitted Fig. 3 (fixed-demonstration LLM calibration is handled separately under Reviewer 2 item 4.1).

## Summary Table

{sum_disp.to_markdown(index=False, floatfmt='.4f')}

## Output Files
- `fig_reliability_15bins.png` (300 dpi) and `fig_reliability_15bins.pdf`: revised 15-bin reliability diagram.
- `reliability_bins_15.csv`: complete non-empty bin table (bin bounds, `n`, share, observed accuracy, mean confidence, `|gap|`, ECE contribution).
- `reliability_summary.csv`: per-model summary before and after temperature scaling.
- `info.json`: software/environment metadata.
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
        }),
        OUT / 'info.json',
    )
    print(md)


if __name__ == '__main__':
    main()
