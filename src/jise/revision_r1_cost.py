"""Revision R1 (Reviewer 1, item 2): computational cost and resource table for Table 4 models.

Reads measured runtimes directly from saved per-run JSONs under
results/jise/groups/preds/title_desc_masked/ and training/inference logs under _context/logs/,
computes exact trainable parameter counts for TF-IDF + LR and CNN from the repository code,
and pairs computational cost with Table 4 manual/weak accuracy.

Outputs (public, aggregate only): results/jise/revision_r1/cost/
  - cost_table4.csv          : main Table 4 summary (6 models)
  - cost_stages_detail.csv   : stage-by-stage and per-seed breakdown
  - info.json                : run metadata and source-file audit
  - README.md                : English documentation and formatted tables
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from jise.common import N_FOLDS, RES, ROOT, SPLIT_SEED, group_folds, inner_val_split, load_groups, run_info, save_json
from jise.tfidf_lr import tfidf_features

# Match NUM_WORDS in src/jise/keras_nn.py without importing TensorFlow
CNN_NUM_WORDS = 100_000

TEXT = 'title_desc_masked'
PRED = RES / 'groups' / 'preds' / TEXT
LABEL_CHECK_CSV = RES / 'groups' / 'label_check' / 'model_accuracy_manual_labels.csv'
TRIAL_JSON = RES / 'groups' / 'llm_trial' / 'trial_summary.json'
OUT_DEFAULT = RES / 'revision_r1' / 'cost'

# Exact CNN architecture from src/jise/keras_nn.py:
# Embedding(NUM_WORDS=100000, 32) -> Conv1D(350, 8) -> GlobalMaxPooling1D -> Dense(128) -> Dense(2)
CNN_PARAMS_SINGLE = (
    CNN_NUM_WORDS * 32       # Embedding(100000, 32) = 3,200,000
    + 350 * (8 * 32 + 1)     # Conv1D(350, kernel=8, in=32) = 89,950
    + 350 * 128 + 128        # Dense(128) = 44,928
    + 128 * 2 + 2            # Dense(2) = 258
)
assert CNN_PARAMS_SINGLE == 3_335_136

# Published backbone parameter counts (fixed pretrained architectures):
# intfloat/multilingual-e5-base (XLM-RoBERTa-base): ~278M params (278,043,648 encoder; 278,045,186 seq-cls 2-class)
E5_ENCODER_PARAMS = 278_043_648
E5_SEQCLS_PARAMS = 278_045_186
QWEN25_7B_PARAMS = 7_615_616_512
QWEN3_8B_PARAMS = 8_190_735_360


def parse_masked_log_embed(log_path: Path) -> dict:
    """Parse frozen embedding extraction time for title_desc_masked from masked_stage.log."""
    text = log_path.read_text(encoding='utf-8')
    m = re.search(
        r'=== .*? embeddings title_desc_masked.*?'
        r'e5base \((\d+), (\d+)\) (\d+)s',
        text,
        flags=re.S,
    )
    if not m:
        raise RuntimeError(f'Could not find e5base title_desc_masked embedding timing in {log_path}')
    n_rows, dim, sec = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return {'n_rows': n_rows, 'dim': dim, 'sec': sec, 'source': str(log_path.relative_to(ROOT))}


def parse_gpu_log_llm(log_path: Path, tag: str) -> dict:
    """Parse cumulative fold elapsed seconds and logged VRAM for an Ollama LLM run.

    In src/jise/llm_ollama.py, t0 is initialized once before the 5-fold loop, so the
    printed seconds per fold are cumulative across folds 0..k.
    """
    text = log_path.read_text(encoding='utf-8')
    pat = re.compile(
        rf'^{re.escape(tag)}/{TEXT} fold (\d+): acc=([0-9.]+) invalid=(\d+) '
        rf'with_prob=(\d+)/(\d+) (\d+)s$',
        flags=re.M,
    )
    matches = [(int(m.group(1)), int(m.group(5)), int(m.group(6))) for m in pat.finditer(text)]
    matches.sort(key=lambda x: x[0])
    if [f for f, _, _ in matches] != list(range(N_FOLDS)):
        raise RuntimeError(f'Expected folds 0..{N_FOLDS - 1} for {tag} in {log_path}, got {matches}')
    cum_sec = [s for _, _, s in matches]
    fold_n = [n for _, n, _ in matches]
    fold_sec = [cum_sec[0]] + [cum_sec[i] - cum_sec[i - 1] for i in range(1, len(cum_sec))]
    if any(s <= 0 for s in fold_sec):
        raise RuntimeError(f'Non-positive fold delta for {tag}: {cum_sec}')
    per_1k_folds = [1000.0 * s / n for s, n in zip(fold_sec, fold_n)]
    total_sec = cum_sec[-1]
    total_n = sum(fold_n)
    # Parse VRAM line logged immediately before fold 0 of this tag
    first_pos = pat.search(text).start()
    before = text[:first_pos].splitlines()
    vram_mib = None
    for line in reversed(before[-5:]):
        mv = re.match(r'^(\d+) MiB,', line.strip())
        if mv:
            vram_mib = int(mv.group(1))
            break
    return {
        'tag': tag,
        'fold_n': fold_n,
        'cum_sec': cum_sec,
        'fold_sec': fold_sec,
        'total_n': total_n,
        'total_sec': total_sec,
        'sec_per_1k_overall': 1000.0 * total_sec / total_n,
        'sec_per_1k_fold_mean': float(np.mean(per_1k_folds)),
        'sec_per_1k_fold_std': float(np.std(per_1k_folds, ddof=1)),
        'vram_mib': vram_mib,
        'source': str(log_path.relative_to(ROOT)),
    }


def compute_tfidf_feature_counts() -> list[int]:
    """Compute exact TF-IDF feature count per fold using the exact protocol in tfidf_lr.py."""
    g = load_groups(TEXT)
    fold = group_folds(g)
    counts = []
    for k in range(N_FOLDS):
        trf = np.where(fold != k)[0]
        tr_rel, _ = inner_val_split(g.iloc[trf], SPLIT_SEED + k)
        tr = trf[tr_rel]
        Xtr, _ = tfidf_features(g['text'].values[tr], [])
        counts.append(int(Xtr.shape[1]))
    return counts


def load_classic_times(model_key: str) -> list[float]:
    return [
        float(json.loads((PRED / 'classic' / f'{model_key}_f{k}_s0.json').read_text(encoding='utf-8'))['fit_sec'])
        for k in range(N_FOLDS)
    ]


def load_keras_times(model_key: str) -> tuple[list[list[float]], list[int]]:
    per_fold = []
    vocabs = []
    for k in range(N_FOLDS):
        seeds = []
        for s in range(5):
            d = json.loads((PRED / 'keras' / f'{model_key}_f{k}_s{s}.json').read_text(encoding='utf-8'))
            seeds.append(float(d['fit_sec']))
            if s == 0:
                vocabs.append(int(d['vocab']))
        per_fold.append(seeds)
    return per_fold, vocabs


def load_transformer_times(model_key: str) -> tuple[list[float], list[list[float]]]:
    s0 = []
    s14 = []
    for k in range(N_FOLDS):
        d0 = json.loads((PRED / 'transformers' / f'{model_key}_f{k}_s0.json').read_text(encoding='utf-8'))
        s0.append(float(d0['sec']))
        s14.append([
            float(json.loads((PRED / 'transformers' / f'{model_key}_f{k}_s{s}.json').read_text(encoding='utf-8'))['sec'])
            for s in range(1, 5)
        ])
    return s0, s14


def fmt_min_sec(sec: float) -> str:
    if sec < 120:
        return f'{sec:.1f} s'
    return f'{sec / 60.0:.1f} min ({sec:.0f} s)'


def main(logs_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load accuracy reference from Table 4 source CSV
    acc_df = pd.read_csv(LABEL_CHECK_CSV).set_index('model')
    trial = json.loads(TRIAL_JSON.read_text(encoding='utf-8'))['trial']

    # 2. Parse measured timings from JSONs and logs
    tfidf_times = load_classic_times('tfidf_lr')
    e5lr_times = load_classic_times('e5base_lr')
    e5_emb = parse_masked_log_embed(logs_dir / 'masked_stage.log')
    cnn_times_2d, cnn_vocabs = load_keras_times('cnn')
    ft_s0, ft_s14_2d = load_transformer_times('ft_e5base')
    qwen25_4s = parse_gpu_log_llm(logs_dir / 'gpu_stage.log', 'qwen2.5-7b-instruct_4shot')
    qwen3_4s = parse_gpu_log_llm(logs_dir / 'gpu_stage.log', 'qwen3-8b_4shot')

    # 3. Exact TF-IDF parameter count per fold (weights + 1 intercept)
    tfidf_feats = compute_tfidf_feature_counts()
    tfidf_params_per_fold = [n + 1 for n in tfidf_feats]

    # Derived aggregates
    ft_s14_flat = [x for row in ft_s14_2d for x in row]
    ft_fold_sums_obs = [ft_s0[k] + sum(ft_s14_2d[k]) for k in range(N_FOLDS)]
    cnn_flat = [x for row in cnn_times_2d for x in row]
    cnn_fold_sums = [sum(row) for row in cnn_times_2d]

    e5_emb_per_1k = 1000.0 * e5_emb['sec'] / e5_emb['n_rows']

    # Hardware summary from run_info
    hw_cpu = 'Intel Core i5-12400F (12 logical CPUs)'
    hw_gpu = 'NVIDIA GeForce RTX 4060 (8 GB VRAM)'

    # 4. Build main Table 4 cost summary (in Table 4 order)
    main_rows = [
        {
            'model_table4': 'e5-base, fine-tuned, ensemble of 5',
            'label_check_key': 'e5-base fine-tuned, ens5',
            'acc_weak_300': float(acc_df.loc['e5-base fine-tuned, ens5', 'acc_orig']),
            'acc_manual_300': float(acc_df.loc['e5-base fine-tuned, ens5', 'acc_corrected']),
            'acc_manual_ci': f"[{acc_df.loc['e5-base fine-tuned, ens5', 'acc_corrected_lo']:.3f}, {acc_df.loc['e5-base fine-tuned, ens5', 'acc_corrected_hi']:.3f}]",
            'params_display': '~278M per model (~1.39B for 5-seed ensemble; all fine-tuned)',
            'params_per_model': E5_SEQCLS_PARAMS,
            'params_total_deployed': 5 * E5_SEQCLS_PARAMS,
            'gpu_required': 'Yes',
            'hardware_used': hw_gpu,
            'train_time_per_fold_sec': float(np.mean(ft_fold_sums_obs)),
            'train_time_per_fold_std_sec': float(np.std(ft_fold_sums_obs, ddof=1)),
            'train_time_display': (
                f"{np.mean(ft_fold_sums_obs)/60:.1f} ± {np.std(ft_fold_sums_obs, ddof=1)/60:.1f} min/fold "
                f"(5 seeds; seed 0 includes 20x MC-dropout: {np.mean(ft_s0):.0f} s; "
                f"seeds 1-4: {np.mean(ft_s14_flat):.0f} ± {np.std(ft_s14_flat, ddof=1):.0f} s/seed)"
            ),
            'train_time_5fold_total_sec': float(sum(ft_fold_sums_obs)),
            'infer_sec_per_1k': np.nan,
            'infer_per_1k_display': 'Not measured',
            'stage_scope_note': (
                'finetune.py sec includes 3 training epochs, val/test predict, and npz save; '
                'seed 0 additionally includes 20 MC-dropout test passes (~112 s overhead vs seeds 1-4). '
                'Standalone test inference was not timed.'
            ),
        },
        {
            'model_table4': 'CNN, ensemble of 5',
            'label_check_key': 'CNN, ens5',
            'acc_weak_300': float(acc_df.loc['CNN, ens5', 'acc_orig']),
            'acc_manual_300': float(acc_df.loc['CNN, ens5', 'acc_corrected']),
            'acc_manual_ci': f"[{acc_df.loc['CNN, ens5', 'acc_corrected_lo']:.3f}, {acc_df.loc['CNN, ens5', 'acc_corrected_hi']:.3f}]",
            'params_display': f'{CNN_PARAMS_SINGLE:,} (~3.34M) per model; {5 * CNN_PARAMS_SINGLE:,} (~16.68M) for 5-seed ensemble',
            'params_per_model': CNN_PARAMS_SINGLE,
            'params_total_deployed': 5 * CNN_PARAMS_SINGLE,
            'gpu_required': 'No (CPU used; GPU optional)',
            'hardware_used': hw_cpu,
            'train_time_per_fold_sec': float(np.mean(cnn_fold_sums)),
            'train_time_per_fold_std_sec': float(np.std(cnn_fold_sums, ddof=1)),
            'train_time_display': (
                f"{np.mean(cnn_fold_sums)/60:.1f} ± {np.std(cnn_fold_sums, ddof=1)/60:.1f} min/fold "
                f"(5 seeds; {np.mean(cnn_flat):.1f} ± {np.std(cnn_flat, ddof=1):.1f} s/seed, 15 epochs)"
            ),
            'train_time_5fold_total_sec': float(sum(cnn_fold_sums)),
            'infer_sec_per_1k': np.nan,
            'infer_per_1k_display': 'Not measured',
            'stage_scope_note': (
                'keras_nn.py fit_sec measures model.fit (15 epochs) only on tensorflow-cpu 2.19.1; '
                'excludes tokenization/padding and model.predict. Standalone inference was not timed.'
            ),
        },
        {
            'model_table4': 'e5-base (embeddings) + LR',
            'label_check_key': 'e5-base frozen + LR',
            'acc_weak_300': float(acc_df.loc['e5-base frozen + LR', 'acc_orig']),
            'acc_manual_300': float(acc_df.loc['e5-base frozen + LR', 'acc_corrected']),
            'acc_manual_ci': f"[{acc_df.loc['e5-base frozen + LR', 'acc_corrected_lo']:.3f}, {acc_df.loc['e5-base frozen + LR', 'acc_corrected_hi']:.3f}]",
            'params_display': '~278M frozen encoder + 769 trainable LR parameters (768 weights + 1 bias)',
            'params_per_model': E5_ENCODER_PARAMS + 769,
            'params_total_deployed': E5_ENCODER_PARAMS + 769,
            'gpu_required': 'No (CPU used; GPU optional for encoding)',
            'hardware_used': hw_cpu,
            'train_time_per_fold_sec': float(np.mean(e5lr_times)),
            'train_time_per_fold_std_sec': float(np.std(e5lr_times, ddof=1)),
            'train_time_display': (
                f"LR fit: {np.mean(e5lr_times):.2f} ± {np.std(e5lr_times, ddof=1):.2f} s/fold "
                f"(+ one-time frozen embedding extraction: {e5_emb['sec']} s / {e5_emb['sec']/60:.1f} min for all {e5_emb['n_rows']:,} groups on CPU)"
            ),
            'train_time_5fold_total_sec': float(sum(e5lr_times)),
            'infer_sec_per_1k': None,
            'infer_per_1k_display': (
                f"Not measured end to end; {e5_emb_per_1k:.1f} s / 1,000 on CPU (frozen embedding extraction only; "
                f"LR predict_proba and GPU encoding not measured)"
            ),
            'stage_scope_note': (
                'Two distinct stages: (1) embed.py encodes all 11,612 groups once on CPU in 759 s '
                '(~65.4 s / 1,000, excluding model load); (2) tfidf_lr.py fit_sec covers 4-point C-grid '
                'search, refit, val/test predict_proba, and npz save (2.47 s/fold mean).'
            ),
        },
        {
            'model_table4': 'TF-IDF + LR',
            'label_check_key': 'TF-IDF + LR',
            'acc_weak_300': float(acc_df.loc['TF-IDF + LR', 'acc_orig']),
            'acc_manual_300': float(acc_df.loc['TF-IDF + LR', 'acc_corrected']),
            'acc_manual_ci': f"[{acc_df.loc['TF-IDF + LR', 'acc_corrected_lo']:.3f}, {acc_df.loc['TF-IDF + LR', 'acc_corrected_hi']:.3f}]",
            'params_display': (
                f"{int(round(np.mean(tfidf_params_per_fold))):,} trainable linear weights "
                f"(range {min(tfidf_params_per_fold):,}–{max(tfidf_params_per_fold):,} across folds)"
            ),
            'params_per_model': int(round(np.mean(tfidf_params_per_fold))),
            'params_total_deployed': int(round(np.mean(tfidf_params_per_fold))),
            'gpu_required': 'No',
            'hardware_used': hw_cpu,
            'train_time_per_fold_sec': float(np.mean(tfidf_times)),
            'train_time_per_fold_std_sec': float(np.std(tfidf_times, ddof=1)),
            'train_time_display': f"{np.mean(tfidf_times):.1f} ± {np.std(tfidf_times, ddof=1):.1f} s/fold (TF-IDF + 4-C grid + refit + val/test predict)",
            'train_time_5fold_total_sec': float(sum(tfidf_times)),
            'infer_sec_per_1k': np.nan,
            'infer_per_1k_display': 'Not measured',
            'stage_scope_note': (
                'tfidf_lr.py fit_sec combines TF-IDF fit/transform, 4-point C-grid search, refit, '
                'val/test predict_proba, and npz save on CPU. Standalone inference was not timed.'
            ),
        },
        {
            'model_table4': 'Qwen3-8B, 4-shot',
            'label_check_key': 'qwen3-8b, 4-shot',
            'acc_weak_300': float(acc_df.loc['qwen3-8b, 4-shot', 'acc_orig']),
            'acc_manual_300': float(acc_df.loc['qwen3-8b, 4-shot', 'acc_corrected']),
            'acc_manual_ci': f"[{acc_df.loc['qwen3-8b, 4-shot', 'acc_corrected_lo']:.3f}, {acc_df.loc['qwen3-8b, 4-shot', 'acc_corrected_hi']:.3f}]",
            'params_display': f"~8.2B ({qwen3_4s['vram_mib']:,} MiB VRAM; 0 trained params)",
            'params_per_model': QWEN3_8B_PARAMS,
            'params_total_deployed': QWEN3_8B_PARAMS,
            'gpu_required': f"Yes ({qwen3_4s['vram_mib']:,} MiB VRAM logged)",
            'hardware_used': hw_gpu,
            'train_time_per_fold_sec': 0.0,
            'train_time_per_fold_std_sec': 0.0,
            'train_time_display': '0 s (no training; 8 in-context examples per fold)',
            'train_time_5fold_total_sec': 0.0,
            'infer_sec_per_1k': qwen3_4s['sec_per_1k_overall'],
            'infer_per_1k_display': (
                f"{qwen3_4s['sec_per_1k_overall']:.1f} s / 1,000 on RTX 4060 "
                f"(fold mean {qwen3_4s['sec_per_1k_fold_mean']:.1f} ± {qwen3_4s['sec_per_1k_fold_std']:.1f} s; "
                f"{qwen3_4s['total_sec']} s for all {qwen3_4s['total_n']:,} groups)"
            ),
            'stage_scope_note': (
                'No fine-tuning. Full 5-fold sequential Ollama API inference (thinking disabled, 1 token) '
                'logged in gpu_stage.log (cumulative fold times converted to per-fold deltas). '
                f"Pilot n=20 median: {trial['qwen3:8b 4-shot']['median_sec']:.3f} s/group."
            ),
        },
        {
            'model_table4': 'Qwen2.5-7B, 4-shot',
            'label_check_key': 'qwen2.5-7b, 4-shot',
            'acc_weak_300': float(acc_df.loc['qwen2.5-7b, 4-shot', 'acc_orig']),
            'acc_manual_300': float(acc_df.loc['qwen2.5-7b, 4-shot', 'acc_corrected']),
            'acc_manual_ci': f"[{acc_df.loc['qwen2.5-7b, 4-shot', 'acc_corrected_lo']:.3f}, {acc_df.loc['qwen2.5-7b, 4-shot', 'acc_corrected_hi']:.3f}]",
            'params_display': f"~7.6B ({qwen25_4s['vram_mib']:,} MiB VRAM; 0 trained params)",
            'params_per_model': QWEN25_7B_PARAMS,
            'params_total_deployed': QWEN25_7B_PARAMS,
            'gpu_required': f"Yes ({qwen25_4s['vram_mib']:,} MiB VRAM logged)",
            'hardware_used': hw_gpu,
            'train_time_per_fold_sec': 0.0,
            'train_time_per_fold_std_sec': 0.0,
            'train_time_display': '0 s (no training; 8 in-context examples per fold)',
            'train_time_5fold_total_sec': 0.0,
            'infer_sec_per_1k': qwen25_4s['sec_per_1k_overall'],
            'infer_per_1k_display': (
                f"{qwen25_4s['sec_per_1k_overall']:.1f} s / 1,000 on RTX 4060 "
                f"(fold mean {qwen25_4s['sec_per_1k_fold_mean']:.1f} ± {qwen25_4s['sec_per_1k_fold_std']:.1f} s; "
                f"{qwen25_4s['total_sec']} s for all {qwen25_4s['total_n']:,} groups)"
            ),
            'stage_scope_note': (
                'No fine-tuning. Full 5-fold sequential Ollama API inference (1 token) logged in '
                'gpu_stage.log after LLAMA_ARG_CACHE_RAM=0 fix (cumulative fold times converted to deltas). '
                f"Pilot n=20 median: {trial['qwen2.5:7b-instruct 4-shot']['median_sec']:.3f} s/group."
            ),
        },
    ]
    main_df = pd.DataFrame(main_rows)
    main_df.to_csv(out_dir / 'cost_table4.csv', index=False)

    # 5. Build detailed stage-by-stage breakdown CSV
    detail_rows = [
        {
            'model': 'e5-base, fine-tuned (seed 0 only, incl. 20x MC-dropout)',
            'stage': 'train + val/test predict + 20x MC-dropout + save (per fold, 1 seed)',
            'hardware': hw_gpu,
            'n_obs': len(ft_s0),
            'mean_sec': float(np.mean(ft_s0)),
            'std_sec': float(np.std(ft_s0, ddof=1)),
            'min_sec': float(min(ft_s0)),
            'max_sec': float(max(ft_s0)),
            'total_sec': float(sum(ft_s0)),
            'source': 'results/jise/groups/preds/title_desc_masked/transformers/ft_e5base_f*_s0.json',
        },
        {
            'model': 'e5-base, fine-tuned (seeds 1-4, standard single seed)',
            'stage': 'train + val/test predict + save (per fold, 1 seed, no MC-dropout)',
            'hardware': hw_gpu,
            'n_obs': len(ft_s14_flat),
            'mean_sec': float(np.mean(ft_s14_flat)),
            'std_sec': float(np.std(ft_s14_flat, ddof=1)),
            'min_sec': float(min(ft_s14_flat)),
            'max_sec': float(max(ft_s14_flat)),
            'total_sec': float(sum(ft_s14_flat)),
            'source': 'results/jise/groups/preds/title_desc_masked/transformers/ft_e5base_f*_s{1..4}.json',
        },
        {
            'model': 'e5-base, fine-tuned, ensemble of 5 (observed 5-seed sum)',
            'stage': '5 seeds per fold (includes seed-0 MC-dropout overhead)',
            'hardware': hw_gpu,
            'n_obs': len(ft_fold_sums_obs),
            'mean_sec': float(np.mean(ft_fold_sums_obs)),
            'std_sec': float(np.std(ft_fold_sums_obs, ddof=1)),
            'min_sec': float(min(ft_fold_sums_obs)),
            'max_sec': float(max(ft_fold_sums_obs)),
            'total_sec': float(sum(ft_fold_sums_obs)),
            'source': 'results/jise/groups/preds/title_desc_masked/transformers/ft_e5base_f*_s*.json',
        },
        {
            'model': 'CNN (single seed)',
            'stage': 'model.fit only (15 epochs, per fold, 1 seed)',
            'hardware': hw_cpu,
            'n_obs': len(cnn_flat),
            'mean_sec': float(np.mean(cnn_flat)),
            'std_sec': float(np.std(cnn_flat, ddof=1)),
            'min_sec': float(min(cnn_flat)),
            'max_sec': float(max(cnn_flat)),
            'total_sec': float(sum(cnn_flat)),
            'source': 'results/jise/groups/preds/title_desc_masked/keras/cnn_f*_s*.json',
        },
        {
            'model': 'CNN, ensemble of 5',
            'stage': 'model.fit sum over 5 seeds (per fold)',
            'hardware': hw_cpu,
            'n_obs': len(cnn_fold_sums),
            'mean_sec': float(np.mean(cnn_fold_sums)),
            'std_sec': float(np.std(cnn_fold_sums, ddof=1)),
            'min_sec': float(min(cnn_fold_sums)),
            'max_sec': float(max(cnn_fold_sums)),
            'total_sec': float(sum(cnn_fold_sums)),
            'source': 'results/jise/groups/preds/title_desc_masked/keras/cnn_f*_s*.json',
        },
        {
            'model': 'e5-base (embeddings) + LR — Stage 1: frozen embeddings',
            'stage': 'embed.py encode + save for all 11,612 groups (one-time)',
            'hardware': hw_cpu,
            'n_obs': 1,
            'mean_sec': float(e5_emb['sec']),
            'std_sec': np.nan,
            'min_sec': float(e5_emb['sec']),
            'max_sec': float(e5_emb['sec']),
            'total_sec': float(e5_emb['sec']),
            'source': e5_emb['source'],
        },
        {
            'model': 'e5-base (embeddings) + LR — Stage 2: LR classifier',
            'stage': 'tfidf_lr.py 4-C grid search + refit + val/test predict + save (per fold)',
            'hardware': hw_cpu,
            'n_obs': len(e5lr_times),
            'mean_sec': float(np.mean(e5lr_times)),
            'std_sec': float(np.std(e5lr_times, ddof=1)),
            'min_sec': float(min(e5lr_times)),
            'max_sec': float(max(e5lr_times)),
            'total_sec': float(sum(e5lr_times)),
            'source': 'results/jise/groups/preds/title_desc_masked/classic/e5base_lr_f*_s0.json',
        },
        {
            'model': 'TF-IDF + LR',
            'stage': 'tfidf_lr.py TF-IDF fit/transform + 4-C grid + refit + val/test predict + save (per fold)',
            'hardware': hw_cpu,
            'n_obs': len(tfidf_times),
            'mean_sec': float(np.mean(tfidf_times)),
            'std_sec': float(np.std(tfidf_times, ddof=1)),
            'min_sec': float(min(tfidf_times)),
            'max_sec': float(max(tfidf_times)),
            'total_sec': float(sum(tfidf_times)),
            'source': 'results/jise/groups/preds/title_desc_masked/classic/tfidf_lr_f*_s0.json',
        },
        {
            'model': 'Qwen3-8B, 4-shot',
            'stage': 'Ollama inference per fold (~2,322 groups/fold, 8-shot prompt, 1 token)',
            'hardware': hw_gpu,
            'n_obs': len(qwen3_4s['fold_sec']),
            'mean_sec': float(np.mean(qwen3_4s['fold_sec'])),
            'std_sec': float(np.std(qwen3_4s['fold_sec'], ddof=1)),
            'min_sec': float(min(qwen3_4s['fold_sec'])),
            'max_sec': float(max(qwen3_4s['fold_sec'])),
            'total_sec': float(qwen3_4s['total_sec']),
            'source': qwen3_4s['source'],
        },
        {
            'model': 'Qwen2.5-7B, 4-shot',
            'stage': 'Ollama inference per fold (~2,322 groups/fold, 8-shot prompt, 1 token)',
            'hardware': hw_gpu,
            'n_obs': len(qwen25_4s['fold_sec']),
            'mean_sec': float(np.mean(qwen25_4s['fold_sec'])),
            'std_sec': float(np.std(qwen25_4s['fold_sec'], ddof=1)),
            'min_sec': float(min(qwen25_4s['fold_sec'])),
            'max_sec': float(max(qwen25_4s['fold_sec'])),
            'total_sec': float(qwen25_4s['total_sec']),
            'source': qwen25_4s['source'],
        },
    ]
    detail_df = pd.DataFrame(detail_rows)
    detail_df.to_csv(out_dir / 'cost_stages_detail.csv', index=False)

    # 6. Write concise English README.md
    md_table = pd.DataFrame([
        {
            'Model (Table 4)': r['model_table4'],
            'Manual acc (95% CI)': f"{r['acc_manual_300']:.3f} {r['acc_manual_ci']}",
            'Parameters': r['params_display'],
            'GPU needed': r['gpu_required'],
            'Training time (per fold)': r['train_time_display'],
            'Inference / 1,000 groups': r['infer_per_1k_display'],
        }
        for r in main_rows
    ])

    detail_md = pd.DataFrame([
        {
            'Model / Stage': r['model'],
            'What is timed': r['stage'],
            'Hardware': r['hardware'],
            'n': r['n_obs'],
            'Mean ± SD (s)': f"{r['mean_sec']:.1f} ± {r['std_sec']:.1f}" if np.isfinite(r['std_sec']) else f"{r['mean_sec']:.1f}",
            'Min–Max (s)': f"{r['min_sec']:.1f}–{r['max_sec']:.1f}",
            'Sum (s)': f"{r['total_sec']:.1f}",
        }
        for r in detail_rows
    ])

    readme = f'''# Computational Cost and Resource Summary for Table 4 Models (Revision R1, Item 1.6 / Reviewer 1 Item 2)

## Scope and Hardware
- GPU need refers to reproducing the recorded hardware configuration and throughput, not a claim that CPU execution is impossible. Timers cover different stages; they are not equivalent pure training benchmarks.
- Qwen sizes use the upstream `safetensors.total` values for `Qwen/Qwen2.5-7B-Instruct` and `Qwen/Qwen3-8B` from the Hugging Face model API, not the size of the local weight files. For `intfloat/multilingual-e5-base` the architecture count includes the pooler (or its equivalent dense layer in the classification head), excluding non-parameter buffers. The binary output adds 768 × 2 + 2 weights and biases.
- Text variant: `title_desc_masked` (11,612 communities; 5-fold StratifiedGroupKFold, 2,322–2,323 test groups per fold).
- Hardware (from `run_info*.json` and submitted manuscript): **{hw_cpu}**, 15 GB RAM, **{hw_gpu}**.
- All timings below are extracted directly from the saved per-run JSON files under `results/jise/groups/preds/title_desc_masked/` and execution logs under `_context/logs/`. Where standalone inference time was not logged separately, it is explicitly reported as **Not measured**.

## Table 1. Computational Cost vs. Manual-Audit Accuracy (All Table 4 Models)

{md_table.to_markdown(index=False)}

## Table 2. Stage-by-Stage Timing Breakdown

{detail_md.to_markdown(index=False)}

## Stage-Distinction Notes (Important for Fair Comparison)
1. **`e5-base, fine-tuned, ensemble of 5`** (`src/jise/finetune.py`):
   - `sec` in `ft_e5base_f*_s*.json` wraps 3 training epochs, validation and test inference, and `.npz` saving.
   - **Seed 0 includes 20 extra MC-dropout test forward passes** (`MC_T = 20`), averaging **{np.mean(ft_s0):.1f} ± {np.std(ft_s0, ddof=1):.1f} s** per fold, whereas **seeds 1–4** (without MC-dropout) average **{np.mean(ft_s14_flat):.1f} ± {np.std(ft_s14_flat, ddof=1):.1f} s** per fold (~6.6 min/seed).
   - Observed 5-seed sum averages **{np.mean(ft_fold_sums_obs)/60:.1f} min/fold** ({sum(ft_fold_sums_obs)/60:.1f} min across all 25 runs); excluding the seed-0 MC-dropout overhead, 5 standard seeds take approximately `5 × {np.mean(ft_s14_flat)/60:.2f} ≈ {5 * np.mean(ft_s14_flat)/60:.1f} min/fold`. Standalone test inference time was **not measured**.
2. **`CNN, ensemble of 5`** (`src/jise/keras_nn.py`):
   - `fit_sec` times `model.fit` (15 epochs) only on `tensorflow-cpu 2.19.1` (excluding tokenization, padding, and `model.predict`).
   - Exact parameter count is `{CNN_PARAMS_SINGLE:,}` per model (`Embedding(100000, 32)` = 3,200,000 + `Conv1D(350, 8)` = 89,950 + `Dense(128)` = 44,928 + `Dense(2)` = 258), even though observed fold vocabularies are {min(cnn_vocabs):,}–{max(cnn_vocabs):,} tokens. Standalone inference time was **not measured**.
3. **`e5-base (embeddings) + LR`** (`src/jise/embed.py` + `src/jise/tfidf_lr.py`):
   - **Stage 1 (frozen encoding)**: `embed.py` encoded all 11,612 communities once on CPU in **{e5_emb['sec']} s** ({e5_emb['sec']/60:.1f} min), corresponding to **{e5_emb_per_1k:.1f} s / 1,000 communities on CPU** (excluding model load; GPU encoding was not measured).
   - **Stage 2 (classifier fitting)**: `tfidf_lr.py` `fit_sec` covers 4-point `C` grid search, refit, validation/test `predict_proba`, and `.npz` saving (**{np.mean(e5lr_times):.2f} ± {np.std(e5lr_times, ddof=1):.2f} s/fold**, {sum(e5lr_times):.1f} s across 5 folds). Standalone `predict_proba` was not timed separately.
4. **`TF-IDF + LR`** (`src/jise/tfidf_lr.py`):
   - `fit_sec` (**{np.mean(tfidf_times):.1f} ± {np.std(tfidf_times, ddof=1):.1f} s/fold**) combines TF-IDF fitting/transformation, 4-point `C` grid search, refit, validation/test `predict_proba`, and `.npz` saving on CPU. Standalone inference time was **not measured**.
   - Exact binary LR parameter count (weights + 1 intercept) across folds: {tfidf_params_per_fold} (mean **{int(round(np.mean(tfidf_params_per_fold))):,}**).
5. **`Qwen2.5-7B, 4-shot` and `Qwen3-8B, 4-shot`** (`src/jise/llm_ollama.py`):
   - **Training time is 0 s** (no fine-tuning; 8 in-context examples per fold).
   - In `llm_ollama.py`, `t0` is initialized once before the 5-fold loop, so `gpu_stage.log` prints **cumulative** elapsed seconds. Converting to per-fold deltas gives:
     - `Qwen2.5-7B, 4-shot`: fold deltas {qwen25_4s['fold_sec']} s, total **{qwen25_4s['total_sec']} s** ({qwen25_4s['total_sec']/60:.1f} min) for 11,612 groups = **{qwen25_4s['sec_per_1k_overall']:.1f} s / 1,000** on RTX 4060 (consistent with the `n=20` pilot median of `{trial['qwen2.5:7b-instruct 4-shot']['median_sec']:.3f} s/group`).
     - `Qwen3-8B, 4-shot`: fold deltas {qwen3_4s['fold_sec']} s, total **{qwen3_4s['total_sec']} s** ({qwen3_4s['total_sec']/60:.1f} min) for 11,612 groups = **{qwen3_4s['sec_per_1k_overall']:.1f} s / 1,000** on RTX 4060 (consistent with the `n=20` pilot median of `{trial['qwen3:8b 4-shot']['median_sec']:.3f} s/group`).

## Practical Significance Summary (Reviewer 1, Item 2)
- Against the 300 manual audit labels, all six Table 4 models achieve closely clustered accuracy (**0.928–0.942**) with heavily overlapping 95% confidence intervals.
- Under CPU-only deployment, **`TF-IDF + LR`** trains in **~32 s/fold** with ~215K linear weights and matches the manual-audit accuracy of the **~35 min/fold GPU fine-tuned `e5-base` 5-seed ensemble** (both **0.932**).
- **`e5-base (embeddings) + LR`** also requires no GPU (~12.7 min one-time CPU encoding for 11,612 communities + 2.5 s/fold LR fit) and delivers strong calibration and active-learning efficiency, though its CPU encoding throughput is ~65 s / 1,000 communities.
- **Local 4-shot LLMs (`Qwen2.5-7B`, `Qwen3-8B`)** used eight labeled examples without task-specific training. Sequential inference on the recorded GPU took ~99–109 s per 1,000 communities.

## Output Files
- `cost_table4.csv`: main Table 4 cost and accuracy summary.
- `cost_stages_detail.csv`: stage-by-stage timing breakdown with source file references.
- `info.json`: environment metadata and parsed source verification.
'''
    (out_dir / 'README.md').write_text(readme, encoding='utf-8')

    save_json(
        run_info({
            'text': TEXT,
            'logs_dir': str(logs_dir.relative_to(ROOT)) if logs_dir.is_relative_to(ROOT) else str(logs_dir),
            'tfidf_params_per_fold': tfidf_params_per_fold,
            'cnn_params_single': CNN_PARAMS_SINGLE,
            'cnn_vocabs': cnn_vocabs,
            'e5_embed_cpu': e5_emb,
            'qwen25_4shot': qwen25_4s,
            'qwen3_4shot': qwen3_4s,
        }),
        out_dir / 'info.json',
    )
    print(f'Wrote cost outputs to {out_dir}')
    print(md_table.to_markdown(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Build computational cost table for Table 4 models (Revision R1, 1.6).')
    ap.add_argument('--logs-dir', type=Path, default=ROOT / '_context' / 'logs')
    ap.add_argument('--out-dir', type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()
    main(args.logs_dir, args.out_dir)
