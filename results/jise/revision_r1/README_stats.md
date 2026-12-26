# JISE revision: statistical checks

All results below use `title_desc_masked`. Paths are relative to this directory unless otherwise noted. The primary reference is the query-derived label, except for analyses explicitly identified as manual. No original results were replaced.

## Reproduction and checks

From the repository root, restore the private prediction archive and the workbook specified in the repository README (source commit `5c78b9c`). The timing audit also needs the private logs. Use Python 3.12, with the following subset of the pinned environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.1.3 pandas==3.0.6 scikit-learn==1.9.1 scipy==1.18.1 openpyxl==3.1.5 matplotlib==3.11.2 tabulate==0.10.0
export PYTHONPATH=src
python -m jise.revision_r1_checks
```

Run without `-O` so assertions remain active. [Input checks](protocol/checks.csv): the workbook SHA-256 matches `data/raw/SHA256SUMS`. All 160 prediction archives match the test indices (including order) and labels of the five outer folds on 11,612 rows, seed 2026. Mean fold accuracies are 0.968395 for frozen e5-base + LR and 0.962625 for TF-IDF + LR.

## R2 §2.4 — No words after masking

[Counts](empty/classes.csv) use the repository's normalized duplicate key (`common.norm_text`), not literal string length. The key lowercases, replaces digit runs with `#`, removes punctuation and emoji except for retained word characters and `#`, and collapses whitespace. A blank key identifies 501 communities (4.31%): 476 other and 25 delivery. Only 408 have a literally empty stripped masked string. The remaining 11,111 nonempty-key rows comprise 5,480 other and 5,631 delivery.

[Accuracy by model](empty/accuracy.csv) pools held-out rows within each stratum. Single and last-epoch scores average correctness over available seeds; ensembles and MC dropout average probabilities before choosing the class. Qwen uses saved hard decisions as in `evaluate_groups.py`, counting invalid answers as errors. Temperature scaling and changes to ranking scores are not separate classifiers. Frozen e5-base + LR scores 0.9501 vs 0.9692; the fine-tuned e5-base ensemble scores 0.9501 vs 0.9788. Always predicting other already gives 476/501 = 0.9501 on the empty stratum. Accuracy there is not evidence of useful discrimination.

## R2 §3.2 — Two training protocols, not a transcription error

[Per-fold trace](protocol/folds.csv) and [means](protocol/means.csv). Both protocols use balanced logistic regression on the same frozen features and outer splits. The comparison changes both training size and regularization; it cannot isolate the effect of either.

* Table 3: `src/jise/tfidf_lr.py` reserves the first inner stratified group fold (seed 2026 + outer fold), selects C from {0.25, 1, 4, 16} by validation accuracy and fits on the inner training portion only (8,360–8,361 rows; 929 held out). The five selected e5 values are 16, 4, 4, 16, 4. `evaluate_groups.py` averages the fold accuracies in [table_all_variants.csv](../groups/title_desc_masked/table_all_variants.csv), variant `single`: e5-base **0.968395** and TF-IDF **0.962625**. The latter separately rounds to 0.963.
* Table 5 and §5.4: `src/jise/active_learning.py` uses **C = 1** on all 9,289–9,290 non-test rows, with no inner holdout. `al_summary.py` averages the five `full_pool` rows of [the saved e5 runs](../groups/active_learning/al_raw_e5base_title_desc_masked.csv) into [al_full_pool.csv](../groups/active_learning/al_full_pool.csv): **0.962970** (0.963). This is a trace of saved training results, not a retraining experiment.

## R2 §3.3 — Paired inference

`src/jise/stats_tests.py` places each held-out probability at its original row index, averaging probabilities across ensemble members and predicting delivery at P(1) ≥ 0.5. Each community contributes once. The main difference is the pooled mean of paired correctness differences, not the mean of five p-values. Fold-specific differences are summarized separately by their unweighted mean, sample SD and number of positive differences.

For each pair, let b and c count A-only and B-only correct decisions. The two-sided exact McNemar p-value tests b under Binomial(b+c, 0.5), with p = 1 when there are no discordances. Holm adjustment covers all ten comparisons together: sort ascending, multiply each p-value by the number of hypotheses remaining, take the running maximum, cap at one and restore original order.

For each of 2,000 replicates per pair, sample 11,485 duplicate-group IDs with replacement from the pooled 11,485 IDs, carrying all rows of each sampled group with multiplicity. Divide the sum of paired differences by the total number of sampled rows. The 2.5th and 97.5th percentiles give the pointwise interval. Empty keys receive distinct singleton IDs. A single NumPy `default_rng(0)` stream advances across pairs. Clustering applies to the interval, not to the McNemar test; neither procedure repeats training.

[Replay](protocol/paired_replay.csv) verified every column of [paired_tests.csv](../groups/stats/paired_tests.csv) in an isolated output directory. For the fine-tuned e5 ensemble vs frozen e5 + LR, b = 157, c = 51, difference 0.00913 (95% interval 0.00656–0.01163), Holm p = 4.98 × 10⁻¹³. This comparison concerns weak labels only.

## R2 §4.2 — Referral for review

[All six models](manual/low_confidence_enrichment.csv) and [methods](manual/README.md). The lowest-confidence decile is defined on the full held-out population, including ties, not within the audit sample. Among 150 weak positives, frozen e5-base + LR referred 10/22 incorrect vs 8/128 correct labels: ratio of referral probabilities 7.27 (95% Katz interval 3.23–16.38), sample odds ratio 12.50 (exact conditional interval 3.58–43.37), two-sided Fisher p = 1.25 × 10⁻⁵. These are nominal per-model tests. The highest class-share-weighted manual accuracy was Qwen2.5-7B 4-shot, 0.9416 (0.9156–0.9675); its referral counts were 7/22 and 17/128 (p = 0.0523). A point estimate does not establish superiority.

## R2 §4.4 — Reliability diagram

`paper_figures.py` used ten equal-width bins and a minimum count of 20. Binary maximum confidence starts at 0.5, explaining the short curves. The replacement [PDF](reliability/fig_reliability_15bins.pdf) and [PNG](reliability/fig_reliability_15bins.png) use the 15 ECE bins on [0,1], omit only empty bins and encode count by marker size. Qwen3-8B uses the five corrected `T_fixed` values from [calibration_by_fold.csv](calibration/calibration_by_fold.csv). The [bins](reliability/reliability_bins_15.csv) yield pooled ECE 0.00697 after scaling. This differs from the mean fold ECE of 0.01346 because the diagram pools predictions before computing absolute calibration gaps.

## R1 §2 — Resource costs

[Table 4 costs](cost/cost_table4.csv) and [timing boundaries](cost/README.md). TF-IDF + LR and the fine-tuned e5 ensemble both round to 0.932 against manual labels. Their recorded pipelines took 31.8 s/fold on CPU and 34.8 min/fold on GPU, respectively, including different ancillary steps. Qwen2.5 and Qwen3 took 99.3 and 108.7 s per 1,000 groups on the recorded GPU. Standalone end-to-end inference for the other models was not measured.

## R2 §2.2 — Second annotation pending

[Agreement procedure and commands](kappa/README.md). The script matches numeric community IDs, excludes and counts unclear responses, and reports agreement, Cohen's kappa with bootstrap intervals and contingency tables overall and for the original delivery stratum. Only synthetic tests have run. Keep individual disagreements and both workbooks private.

## R2 §4.1 — Four-shot calibration

`llm_ollama.py` disables thinking and samples four examples per class outside the test fold. The issue affects temperature selection, not the original test prompts. For each model, [the audit](calibration/overlap_audit_by_fold.csv) found test examples in 20/20 outer/neighbor prompt pairs (40 occurrences), affecting all 4,645 validation scores. The completed run used the eight saved examples in their original order for the target fold, removed four overlapping validation rows across folds per model and obtained 4,641 fresh scores per model. Each fitted temperature was applied to the saved test predictions from the corresponding fold.

[Fold means and sample SD](calibration/calibration_summary.csv): mean ECE / NLL before → original scaling → corrected scaling: Qwen2.5 0.0481 / 0.4092 → 0.0431 / 0.2256 → **0.0178 / 0.2072**; Qwen3 0.0588 / 0.6159 → 0.0218 / 0.1939 → **0.0135 / 0.1901**. For Qwen2.5, fold 0 (0.12865 → 0.02398) accounted for 82.9% of the net ECE reduction from original to corrected scaling, not from the unscaled baseline. See [calibration details](calibration/README.md) for the repeatability check and variability across folds.

```bash
python -m jise.revision_r1_manual
python -m jise.revision_r1_reliability
python -m jise.revision_r1_cost
python -m jise.revision_r1_kappa --self-test
python -m jise.revision_r1_llm_calibration --mode audit --out-dir _context/calibration_replay
python -m jise.revision_r1_llm_calibration --mode self-test
```
