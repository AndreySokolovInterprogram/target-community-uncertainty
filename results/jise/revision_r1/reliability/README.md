# Reliability Diagrams: 15-Bin Alignment (Revision R1, Item 1.5 / Reviewer 2 item 4.4)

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

| Model                               | Stage     |   Non-empty bins (of 15) |   Min bin n |   Max bin n |   ECE (15 bins, pooled) | ECE (15 bins, 5-fold mean ± SD)   |   ECE (10 bins, pooled) |
|:------------------------------------|:----------|-------------------------:|------------:|------------:|------------------------:|:----------------------------------|------------------------:|
| e5-base, fine-tuned (ensemble of 5) | Before TS |                        8 |          25 |       10921 |                  0.0058 | 0.0077 ± 0.0023                   |                  0.0054 |
| e5-base, frozen + LR                | Before TS |                        8 |          49 |        9095 |                  0.0231 | 0.0245 ± 0.0078                   |                  0.0231 |
| CNN (ensemble of 5)                 | Before TS |                        8 |          41 |       10364 |                  0.0097 | 0.0124 ± 0.0035                   |                  0.0097 |
| Qwen3-8B, 4-shot                    | Before TS |                        8 |           9 |       11391 |                  0.0581 | 0.0588 ± 0.0126                   |                  0.0581 |
| e5-base, fine-tuned (ensemble of 5) | After TS  |                        8 |          29 |       10825 |                  0.0028 | 0.0065 ± 0.0021                   |                  0.0026 |
| e5-base, frozen + LR                | After TS  |                        8 |          33 |       10053 |                  0.0060 | 0.0087 ± 0.0022                   |                  0.0042 |
| CNN (ensemble of 5)                 | After TS  |                        8 |          49 |        9856 |                  0.0065 | 0.0102 ± 0.0041                   |                  0.0056 |
| Qwen3-8B, 4-shot                    | After TS  |                        8 |          51 |        9206 |                  0.0070 | 0.0135 ± 0.0044                   |                  0.0068 |

## Qwen3-8B, 4-shot Per-Fold Verification (Leakage-Free `T_fixed`)

| Fold                   | n_test       | T_fixed         | ECE before (15 bins)   | ECE after fixed TS (15 bins)   |
|:-----------------------|:-------------|:----------------|:-----------------------|:-------------------------------|
| 0                      | 2,323        | 4.1318          | 0.0429                 | 0.0158                         |
| 1                      | 2,323        | 5.1118          | 0.0705                 | 0.0116                         |
| 2                      | 2,322        | 6.0625          | 0.0596                 | 0.0096                         |
| 3                      | 2,322        | 5.0647          | 0.0495                 | 0.0103                         |
| 4                      | 2,322        | 4.4776          | 0.0715                 | 0.0201                         |
| 5-fold mean ± SD       | 11,612 total | 4.9697 ± 0.7361 | 0.0588 ± 0.0126        | 0.0135 ± 0.0044                |
| Pooled OOF (all folds) | 11,612       | per-fold        | 0.0581                 | 0.0070                         |

## Output Files
- `fig_reliability_15bins.png` (300 dpi) and `fig_reliability_15bins.pdf`: revised 15-bin reliability diagram.
- `reliability_bins_15.csv`: complete non-empty bin table (bin bounds, `n`, share, observed accuracy, mean confidence, `|gap|`, ECE contribution).
- `reliability_summary.csv`: per-model summary before and after temperature scaling (pooled and 5-fold mean ± SD ECE).
- `info.json`: software/environment metadata and per-fold `T_fixed` verification.
