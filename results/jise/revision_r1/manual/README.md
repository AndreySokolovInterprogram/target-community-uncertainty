# Manual Audit: Low-Confidence Enrichment (Revision R1, Item 1.4 / Reviewer 2 item 4.2)

## Scope and Reproduction
- Dataset: 300 manually audited groups (150 weak-labelled `delivery`, 150 `other`; seed `20261020`, `title_desc_masked` OOF predictions).
- Within the 150 weak-labelled `delivery` groups, 22 are falsely labelled (`wrong = 1`) and 128 are confirmed `delivery`.
- All counts and class-share-weighted accuracies match `results/jise/groups/label_check/` exactly (asserted in code; bootstrap `B = 4000`, `seed = 0`).
- For `e5-base frozen + LR`, the reported counts are reproduced exactly: **10/22 (45.5%)** false deliveries vs **8/128 (6.2%)** true deliveries in the lowest-confidence decile (`RR = 7.27`, 95% CI `[3.23, 16.38]`; `OR = 12.50`, 95% exact CI `[3.58, 43.37]`; two-sided Fisher `p = 1.25e-05`).

## Statistical Methods
- Lowest-confidence decile threshold: 10th percentile of `max(P(1), 1 - P(1))` over all 11,612 groups (`conf <= quantile(0.10)`).
- Two-sided Fisher's exact test (`scipy.stats.fisher_exact`).
- Risk ratio (ratio of proportions) with 95% Katz log confidence interval (`scipy.stats.contingency.relative_risk`).
- Sample odds ratio (`ad/bc`) reported alongside exact conditional 95% CI (`scipy.stats.contingency.odds_ratio(..., kind='conditional')`; both sample and conditional MLE OR are stored in the CSVs).

## Best Model by Manual Labels
- By point estimate on class-share-weighted manual accuracy, **`qwen2.5-7b, 4-shot`** ranks highest at **0.942** (95% CI `[0.916, 0.968]`), whereas all six models have overlapping 95% CIs (`0.928` to `0.942`).
- Against weak (original) labels, **`e5-base fine-tuned, ens5`** ranks highest (**0.984** on the 300 audited groups; **0.9775** on all 11,612 groups).

## Table 1. Lowest-Confidence Decile Enrichment (All Table 4 Models)

| Model                                | Manual acc (95% CI)   | False delivery (n=22)   | True delivery (n=128)   | Risk ratio (95% CI)   | Odds ratio (95% exact CI)   |   Fisher p (2-sided) |
|:-------------------------------------|:----------------------|:------------------------|:------------------------|:----------------------|:----------------------------|---------------------:|
| e5-base fine-tuned, ens5 [best weak] | 0.932 [0.903, 0.958]  | 8/22 (36.4%)            | 6/128 (4.7%)            | 7.76 [2.98, 20.20]    | 11.62 [2.96, 45.96]         |             0.0001   |
| e5-base frozen + LR                  | 0.928 [0.899, 0.954]  | 10/22 (45.5%)           | 8/128 (6.2%)            | 7.27 [3.23, 16.38]    | 12.50 [3.58, 43.37]         |             1.25e-05 |
| TF-IDF + LR                          | 0.932 [0.902, 0.958]  | 13/22 (59.1%)           | 16/128 (12.5%)          | 4.73 [2.66, 8.40]     | 10.11 [3.32, 31.02]         |             6.38e-06 |
| CNN, ens5                            | 0.932 [0.903, 0.958]  | 9/22 (40.9%)            | 8/128 (6.2%)            | 6.55 [2.83, 15.13]    | 10.38 [2.92, 36.30]         |             7.19e-05 |
| qwen2.5-7b, 4-shot [best manual]     | 0.942 [0.916, 0.968]  | 7/22 (31.8%)            | 17/128 (13.3%)          | 2.40 [1.13, 5.10]     | 3.05 [0.91, 9.36]           |             0.0523   |
| qwen3-8b, 4-shot                     | 0.931 [0.902, 0.958]  | 7/22 (31.8%)            | 10/128 (7.8%)           | 4.07 [1.73, 9.56]     | 5.51 [1.51, 18.72]          |             0.0042   |

## Table 2. Combined Flag: Predicted "other" OR Lowest-Confidence Decile

Because `qwen2.5-7b, 4-shot` was not trained on weak labels, it predicts `other` directly for 14/22 false deliveries (often with high confidence), so the lowest-confidence decile alone catches 7/22 (`RR = 2.40`, `p = 0.0523`), whereas the combined flag (`predicted other` or lowest-confidence decile) catches 18/22 vs 23/128 (`RR = 4.55`, `p = 8.93e-09`).

| Model                                |   Manual acc (95% CI) | False delivery (n=22)   | True delivery (n=128)   | Risk ratio (95% CI)   | Odds ratio (95% exact CI)   |   Fisher p (2-sided) |
|:-------------------------------------|----------------------:|:------------------------|:------------------------|:----------------------|:----------------------------|---------------------:|
| e5-base fine-tuned, ens5 [best weak] |                 0.932 | 9/22 (40.9%)            | 6/128 (4.7%)            | 8.73 [3.45, 22.09]    | 14.08 [3.69, 54.88]         |             1.77e-05 |
| e5-base frozen + LR                  |                 0.928 | 11/22 (50.0%)           | 10/128 (7.8%)           | 6.40 [3.09, 13.24]    | 11.80 [3.58, 38.44]         |             7.7e-06  |
| TF-IDF + LR                          |                 0.932 | 14/22 (63.6%)           | 16/128 (12.5%)          | 5.09 [2.92, 8.88]     | 12.25 [3.97, 38.65]         |             1e-06    |
| CNN, ens5                            |                 0.932 | 11/22 (50.0%)           | 9/128 (7.0%)            | 7.11 [3.34, 15.14]    | 13.22 [3.92, 44.25]         |             3.97e-06 |
| qwen2.5-7b, 4-shot [best manual]     |                 0.942 | 18/22 (81.8%)           | 23/128 (18.0%)          | 4.55 [2.99, 6.93]     | 20.54 [5.86, 88.78]         |             8.93e-09 |
| qwen3-8b, 4-shot                     |                 0.931 | 16/22 (72.7%)           | 13/128 (10.2%)          | 7.16 [4.03, 12.73]    | 23.59 [7.01, 84.33]         |             2.06e-09 |

## Output Files
- `low_confidence_enrichment.csv`: full metrics for Table 1 (includes Wilson CIs, decile thresholds, actual decile shares, sample and conditional MLE OR).
- `flagged_or_other_enrichment.csv`: full metrics for Table 2.
- `info.json`: software/environment metadata and reproduction check flags.
