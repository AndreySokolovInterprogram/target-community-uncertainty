# Revision R1 — Leakage-Free 4-Shot LLM Temperature Scaling

This directory contains the overlap audit, baseline/original calibration metrics, and runnable artifacts for fixing 4-shot LLM temperature scaling (`title_desc_masked`, `qwen2.5:7b-instruct` and `qwen3:8b`) via `src/jise/revision_r1_llm_calibration.py`.

## 1. Issue in the Original Scheme

In `src/jise/stats_tests.py`, temperature `T` for outer test fold `k` was fitted on the out-of-fold (OOF) predictions of the inner validation split drawn from training folds (`fold != k`). For 0-shot LLMs there are no in-context examples, so OOF predictions are unaffected. For 4-shot LLMs, however, each validation item in fold `j != k` had been scored using fold `j`'s 8-example prompt (`shots_idx`), which was drawn from `fold != j` and therefore could contain examples from outer test fold `k`.

## 2. Overlap Audit (Old Scheme)

Across all 5 outer folds (`n_va_old = 929` per fold, `4,645` total per model; both 4-shot models share the same deterministic `shots_idx` per fold):

- **Neighbor prompts containing >=1 test-fold example:** `20 / 20` (4/4 neighbor folds for every test fold `k`).
- **Validation items scored with a prompt containing >=1 test-fold example:** `4,645 / 4,645` (`100.0%`).
- **Test-fold examples appearing in neighbor prompts:** `5` (fold 0), `8` (fold 1), `6` (fold 2), `10` (fold 3), `11` (fold 4) — `40` occurrences total (`40` unique per-fold test examples across folds).
- **Clean validation size for the fixed scheme:** `4,641` per model (`927, 929, 929, 929, 927` across folds 0–4; 2 prompt examples fall in the inner validation split of fold 0 and 2 in fold 4 and are excluded). Zero `dup_group` overlap exists between `shots_idx` and either test fold `k` or `va_clean`.

## 3. Completed four-shot calibration

Both models completed all five folds. The [fold results](calibration_by_fold.csv) include 4,641 valid validation probabilities per model and no invalid responses. The [summary](calibration_summary.csv) reports unweighted means ± sample SD across folds. Original scaling is retained only for comparison.

| Model | Metric | Unscaled | Original | Fixed demonstrations |
|---|---|---:|---:|---:|
| Qwen2.5-7B | ECE | 0.0481 ± 0.0131 | 0.0431 ± 0.0481 | 0.0178 ± 0.0085 |
| Qwen2.5-7B | NLL | 0.4092 ± 0.0990 | 0.2256 ± 0.0345 | 0.2072 ± 0.0194 |
| Qwen2.5-7B | T | 1 | 2.9193 ± 0.2375 | 2.9628 ± 0.8281 |
| Qwen3-8B | ECE | 0.0588 ± 0.0126 | 0.0218 ± 0.0109 | 0.0135 ± 0.0044 |
| Qwen3-8B | NLL | 0.6159 ± 0.1402 | 0.1939 ± 0.0282 | 0.1901 ± 0.0314 |
| Qwen3-8B | T | 1 | 4.9479 ± 0.3000 | 4.9697 ± 0.7361 |

For Qwen2.5, fold 0 accounted for **82.9%** of the net ECE reduction **relative to original scaling**: (0.128649 − 0.023978) divided by the sum of the five original-minus-fixed differences. Across folds 1–4 the mean changed from 0.02168 to 0.01628; fold 3 worsened slightly. This concentration does not describe the comparison with unscaled probabilities: fold 0 started at 0.02561 before scaling.

In the [fold-0 check](sanity_check_f0.json), all 100 hard decisions per model matched. Probabilities were not identical: mean absolute differences were 0.00555 and 0.00290 (maxima 0.07842 and 0.09747) for Qwen2.5 and Qwen3 respectively. The test scores use the saved predictions, not the check responses.

## 4. Leakage-Free Procedure

For each model and outer fold `k`:

1. Load fold `k`'s exact saved `shots_idx` (all 8 examples lie strictly in `fold != k`).
2. Score the inner validation split `va_clean` (inner validation of `fold != k` with `shots_idx` excluded; `4,641` queries per model, `9,282` total) through Ollama with identical prompt (`SYSTEM`, `user_msg`) and decoding settings (`think=False`, `temperature=0`, `seed=0`, `num_predict=1`, `logprobs=True`, `top_logprobs=10`).
3. Save atomic per-fold checkpoints to `results/jise/revision_r1/calibration/cache/val_cal_<model>_f<k>.npz` and update CSV/JSON outputs after every completed fold (automatically resuming on restart).
4. Fit `T_fixed` on `va_clean` logits and apply `T_fixed` to fold `k`'s saved test logits (`te_idx`).

## 5. Commands

Run from the repository root. Use a separate output directory for reproduction: an audit without private checkpoints would otherwise overwrite the completed estimates with empty fixed columns.

```bash
# 1. CPU-only overlap audit + baseline/old tables (no Ollama required)
PYTHONPATH=src .venv/bin/python -m jise.revision_r1_llm_calibration --mode audit --out-dir _context/calibration_replay

# 2. Offline end-to-end self-test with synthetic responses and checkpoint resume (temp dir only)
PYTHONPATH=src .venv/bin/python -m jise.revision_r1_llm_calibration --mode self-test

# 3. GPU host: 100-example fold-0 sanity check against saved test predictions before full run
PYTHONPATH=src .venv/bin/python -m jise.revision_r1_llm_calibration --mode check --check-limit 100 --out-dir _context/calibration_replay

# 4. GPU host: full resumable leakage-free calibration (writes checkpoints + updates CSVs per fold)
PYTHONPATH=src .venv/bin/python -m jise.revision_r1_llm_calibration --mode run --out-dir _context/calibration_replay
```

Optional flags: `--url http://localhost:11434/api/chat`, `--models qwen2.5:7b-instruct,qwen3:8b`, `--folds 0,1`, `--overwrite`.

## 6. Files

- `overlap_audit_by_fold.csv` / `overlap_audit_summary.csv` — exact prompt-overlap counts in the original scheme.
- `calibration_by_fold.csv` / `calibration_summary.csv` — `before`, `after_old`, and `after_fixed` (populated on `--mode run`) metrics.
- `info.json` — run metadata, prompt settings, and completion status.
- `sanity_check_f0.json` — created by `--mode check` on the GPU host.
- `cache/val_cal_<model>_f<k>.npz` — private per-fold predictions. Do not commit. Use `--cache-dir _context/calibration_cache` for both audit and run when storing checkpoints outside the results tree. Exclude `_context/` locally before use.
