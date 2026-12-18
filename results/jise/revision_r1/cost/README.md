# Computational Cost and Resource Summary for Table 4 Models (Revision R1, Item 1.6 / Reviewer 1 Item 2)

## Scope and Hardware
- GPU need refers to reproducing the recorded hardware configuration and throughput, not a claim that CPU execution is impossible. Timers cover different stages; they are not equivalent pure training benchmarks.
- Qwen sizes use the upstream `safetensors.total` values for `Qwen/Qwen2.5-7B-Instruct` and `Qwen/Qwen3-8B` from the Hugging Face model API, not the size of the local weight files. For `intfloat/multilingual-e5-base` the architecture count includes the pooler (or its equivalent dense layer in the classification head), excluding non-parameter buffers. The binary output adds 768 × 2 + 2 weights and biases.
- Text variant: `title_desc_masked` (11,612 communities; 5-fold StratifiedGroupKFold, 2,322–2,323 test groups per fold).
- Hardware (from `run_info*.json` and submitted manuscript): **Intel Core i5-12400F (12 logical CPUs)**, 15 GB RAM, **NVIDIA GeForce RTX 4060 (8 GB VRAM)**.
- All timings below are extracted directly from the saved per-run JSON files under `results/jise/groups/preds/title_desc_masked/` and execution logs under `_context/logs/`. Where standalone inference time was not logged separately, it is explicitly reported as **Not measured**.

## Table 1. Computational Cost vs. Manual-Audit Accuracy (All Table 4 Models)

| Model (Table 4)                    | Manual acc (95% CI)   | Parameters                                                                | GPU needed                               | Training time (per fold)                                                                                           | Inference / 1,000 groups                                                                                                          |
|:-----------------------------------|:----------------------|:--------------------------------------------------------------------------|:-----------------------------------------|:-------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------|
| e5-base, fine-tuned, ensemble of 5 | 0.932 [0.903, 0.958]  | ~278M per model (~1.39B for 5-seed ensemble; all fine-tuned)              | Yes                                      | 34.8 ± 3.1 min/fold (5 seeds; seed 0 includes 20x MC-dropout: 507 s; seeds 1-4: 395 ± 44 s/seed)                   | Not measured                                                                                                                      |
| CNN, ensemble of 5                 | 0.932 [0.903, 0.958]  | 3,335,136 (~3.34M) per model; 16,675,680 (~16.68M) for 5-seed ensemble    | No (CPU used; GPU optional)              | 13.2 ± 0.7 min/fold (5 seeds; 158.1 ± 7.8 s/seed, 15 epochs)                                                       | Not measured                                                                                                                      |
| e5-base (embeddings) + LR          | 0.928 [0.899, 0.954]  | ~278M frozen encoder + 769 trainable LR parameters (768 weights + 1 bias) | No (CPU used; GPU optional for encoding) | LR fit: 2.47 ± 0.80 s/fold (+ one-time frozen embedding extraction: 759 s / 12.7 min for all 11,612 groups on CPU) | Not measured end to end; 65.4 s / 1,000 on CPU (frozen embedding extraction only; LR predict_proba and GPU encoding not measured) |
| TF-IDF + LR                        | 0.932 [0.902, 0.958]  | 214,772 trainable linear weights (range 214,147–215,366 across folds)     | No                                       | 31.8 ± 4.1 s/fold (TF-IDF + 4-C grid + refit + val/test predict)                                                   | Not measured                                                                                                                      |
| Qwen3-8B, 4-shot                   | 0.931 [0.902, 0.958]  | ~8.2B (6,842 MiB VRAM; 0 trained params)                                  | Yes (6,842 MiB VRAM logged)              | 0 s (no training; 8 in-context examples per fold)                                                                  | 108.7 s / 1,000 on RTX 4060 (fold mean 108.7 ± 4.0 s; 1262 s for all 11,612 groups)                                               |
| Qwen2.5-7B, 4-shot                 | 0.942 [0.916, 0.968]  | ~7.6B (5,698 MiB VRAM; 0 trained params)                                  | Yes (5,698 MiB VRAM logged)              | 0 s (no training; 8 in-context examples per fold)                                                                  | 99.3 s / 1,000 on RTX 4060 (fold mean 99.3 ± 4.4 s; 1153 s for all 11,612 groups)                                                 |

## Table 2. Stage-by-Stage Timing Breakdown

| Model / Stage                                            | What is timed                                                                            | Hardware                               |   n | Mean ± SD (s)   | Min–Max (s)   |   Sum (s) |
|:---------------------------------------------------------|:-----------------------------------------------------------------------------------------|:---------------------------------------|----:|:----------------|:--------------|----------:|
| e5-base, fine-tuned (seed 0 only, incl. 20x MC-dropout)  | train + val/test predict + 20x MC-dropout + save (per fold, 1 seed)                      | NVIDIA GeForce RTX 4060 (8 GB VRAM)    |   5 | 507.2 ± 38.9    | 485.7–576.6   |    2536.2 |
| e5-base, fine-tuned (seeds 1-4, standard single seed)    | train + val/test predict + save (per fold, 1 seed, no MC-dropout)                        | NVIDIA GeForce RTX 4060 (8 GB VRAM)    |  20 | 394.8 ± 44.5    | 365.0–528.4   |    7896.9 |
| e5-base, fine-tuned, ensemble of 5 (observed 5-seed sum) | 5 seeds per fold (includes seed-0 MC-dropout overhead)                                   | NVIDIA GeForce RTX 4060 (8 GB VRAM)    |   5 | 2086.6 ± 187.8  | 1956.6–2409.6 |   10433.1 |
| CNN (single seed)                                        | model.fit only (15 epochs, per fold, 1 seed)                                             | Intel Core i5-12400F (12 logical CPUs) |  25 | 158.1 ± 7.8     | 141.2–168.1   |    3952.9 |
| CNN, ensemble of 5                                       | model.fit sum over 5 seeds (per fold)                                                    | Intel Core i5-12400F (12 logical CPUs) |   5 | 790.6 ± 41.3    | 718.6–820.7   |    3952.9 |
| e5-base (embeddings) + LR — Stage 1: frozen embeddings   | embed.py encode + save for all 11,612 groups (one-time)                                  | Intel Core i5-12400F (12 logical CPUs) |   1 | 759.0           | 759.0–759.0   |     759   |
| e5-base (embeddings) + LR — Stage 2: LR classifier       | tfidf_lr.py 4-C grid search + refit + val/test predict + save (per fold)                 | Intel Core i5-12400F (12 logical CPUs) |   5 | 2.5 ± 0.8       | 1.7–3.6       |      12.4 |
| TF-IDF + LR                                              | tfidf_lr.py TF-IDF fit/transform + 4-C grid + refit + val/test predict + save (per fold) | Intel Core i5-12400F (12 logical CPUs) |   5 | 31.8 ± 4.1      | 28.2–38.7     |     158.8 |
| Qwen3-8B, 4-shot                                         | Ollama inference per fold (~2,322 groups/fold, 8-shot prompt, 1 token)                   | NVIDIA GeForce RTX 4060 (8 GB VRAM)    |   5 | 252.4 ± 9.3     | 242.0–264.0   |    1262   |
| Qwen2.5-7B, 4-shot                                       | Ollama inference per fold (~2,322 groups/fold, 8-shot prompt, 1 token)                   | NVIDIA GeForce RTX 4060 (8 GB VRAM)    |   5 | 230.6 ± 10.3    | 220.0–244.0   |    1153   |

## Stage-Distinction Notes (Important for Fair Comparison)
1. **`e5-base, fine-tuned, ensemble of 5`** (`src/jise/finetune.py`):
   - `sec` in `ft_e5base_f*_s*.json` wraps 3 training epochs, validation and test inference, and `.npz` saving.
   - **Seed 0 includes 20 extra MC-dropout test forward passes** (`MC_T = 20`), averaging **507.2 ± 38.9 s** per fold, whereas **seeds 1–4** (without MC-dropout) average **394.8 ± 44.5 s** per fold (~6.6 min/seed).
   - Observed 5-seed sum averages **34.8 min/fold** (173.9 min across all 25 runs); excluding the seed-0 MC-dropout overhead, 5 standard seeds take approximately `5 × 6.58 ≈ 32.9 min/fold`. Standalone test inference time was **not measured**.
2. **`CNN, ensemble of 5`** (`src/jise/keras_nn.py`):
   - `fit_sec` times `model.fit` (15 epochs) only on `tensorflow-cpu 2.19.1` (excluding tokenization, padding, and `model.predict`).
   - Exact parameter count is `3,335,136` per model (`Embedding(100000, 32)` = 3,200,000 + `Conv1D(350, 8)` = 89,950 + `Dense(128)` = 44,928 + `Dense(2)` = 258), even though observed fold vocabularies are 56,690–57,384 tokens. Standalone inference time was **not measured**.
3. **`e5-base (embeddings) + LR`** (`src/jise/embed.py` + `src/jise/tfidf_lr.py`):
   - **Stage 1 (frozen encoding)**: `embed.py` encoded all 11,612 communities once on CPU in **759 s** (12.7 min), corresponding to **65.4 s / 1,000 communities on CPU** (excluding model load; GPU encoding was not measured).
   - **Stage 2 (classifier fitting)**: `tfidf_lr.py` `fit_sec` covers 4-point `C` grid search, refit, validation/test `predict_proba`, and `.npz` saving (**2.47 ± 0.80 s/fold**, 12.4 s across 5 folds). Standalone `predict_proba` was not timed separately.
4. **`TF-IDF + LR`** (`src/jise/tfidf_lr.py`):
   - `fit_sec` (**31.8 ± 4.1 s/fold**) combines TF-IDF fitting/transformation, 4-point `C` grid search, refit, validation/test `predict_proba`, and `.npz` saving on CPU. Standalone inference time was **not measured**.
   - Exact binary LR parameter count (weights + 1 intercept) across folds: [215366, 215324, 214564, 214147, 214457] (mean **214,772**).
5. **`Qwen2.5-7B, 4-shot` and `Qwen3-8B, 4-shot`** (`src/jise/llm_ollama.py`):
   - **Training time is 0 s** (no fine-tuning; 8 in-context examples per fold).
   - In `llm_ollama.py`, `t0` is initialized once before the 5-fold loop, so `gpu_stage.log` prints **cumulative** elapsed seconds. Converting to per-fold deltas gives:
     - `Qwen2.5-7B, 4-shot`: fold deltas [220, 222, 238, 244, 229] s, total **1153 s** (19.2 min) for 11,612 groups = **99.3 s / 1,000** on RTX 4060 (consistent with the `n=20` pilot median of `0.098 s/group`).
     - `Qwen3-8B, 4-shot`: fold deltas [242, 246, 264, 260, 250] s, total **1262 s** (21.0 min) for 11,612 groups = **108.7 s / 1,000** on RTX 4060 (consistent with the `n=20` pilot median of `0.107 s/group`).

## Practical Significance Summary (Reviewer 1, Item 2)
- Against the 300 manual audit labels, all six Table 4 models achieve closely clustered accuracy (**0.928–0.942**) with heavily overlapping 95% confidence intervals.
- Under CPU-only deployment, **`TF-IDF + LR`** trains in **~32 s/fold** with ~215K linear weights and matches the manual-audit accuracy of the **~35 min/fold GPU fine-tuned `e5-base` 5-seed ensemble** (both **0.932**).
- **`e5-base (embeddings) + LR`** also requires no GPU (~12.7 min one-time CPU encoding for 11,612 communities + 2.5 s/fold LR fit) and delivers strong calibration and active-learning efficiency, though its CPU encoding throughput is ~65 s / 1,000 communities.
- **Local 4-shot LLMs (`Qwen2.5-7B`, `Qwen3-8B`)** used eight labeled examples without task-specific training. Sequential inference on the recorded GPU took ~99–109 s per 1,000 communities.

## Output Files
- `cost_table4.csv`: main Table 4 cost and accuracy summary.
- `cost_stages_detail.csv`: stage-by-stage timing breakdown with source file references.
- `info.json`: environment metadata and parsed source verification.
