# Reliability Diagrams: 15-Bin Alignment (Revision R1, Item 1.5 / Reviewer 2 item 4.4)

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

| Model                               | Stage     |   Non-empty bins (of 15) |   Min bin n |   Max bin n |   ECE (15 bins) |   ECE (10 bins) |
|:------------------------------------|:----------|-------------------------:|------------:|------------:|----------------:|----------------:|
| e5-base, fine-tuned (ensemble of 5) | Before TS |                        8 |          25 |       10921 |          0.0058 |          0.0054 |
| e5-base, frozen + LR                | Before TS |                        8 |          49 |        9095 |          0.0231 |          0.0231 |
| CNN (ensemble of 5)                 | Before TS |                        8 |          41 |       10364 |          0.0097 |          0.0097 |
| Qwen3-8B, 4-shot                    | Before TS |                        8 |           9 |       11391 |          0.0581 |          0.0581 |
| e5-base, fine-tuned (ensemble of 5) | After TS  |                        8 |          29 |       10825 |          0.0028 |          0.0026 |
| e5-base, frozen + LR                | After TS  |                        8 |          33 |       10053 |          0.0060 |          0.0042 |
| CNN (ensemble of 5)                 | After TS  |                        8 |          49 |        9856 |          0.0065 |          0.0056 |
| Qwen3-8B, 4-shot                    | After TS  |                        8 |          54 |        9181 |          0.0072 |          0.0072 |

## Output Files
- `fig_reliability_15bins.png` (300 dpi) and `fig_reliability_15bins.pdf`: revised 15-bin reliability diagram.
- `reliability_bins_15.csv`: complete non-empty bin table (bin bounds, `n`, share, observed accuracy, mean confidence, `|gap|`, ECE contribution).
- `reliability_summary.csv`: per-model summary before and after temperature scaling.
- `info.json`: software/environment metadata.
