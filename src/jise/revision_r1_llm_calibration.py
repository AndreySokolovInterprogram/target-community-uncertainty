"""Leakage-free temperature scaling for 4-shot local LLMs (Revision R1, Reviewer 2 point 4.1).

In stats_tests.py, temperature T for outer test fold k was fitted on out-of-fold predictions of the
inner validation split of the training folds (fold != k). Because each validation item i in fold j != k
had been scored using fold j's 4-shot prompt, those prompts could (and did) contain few-shot examples
drawn from test fold k.

This script fixes the calibration procedure for qwen2.5:7b-instruct and qwen3:8b (4-shot, title_desc_masked):
1. Audits the exact prompt-example overlap in the original stats_tests.py scheme.
2. Reproduces uncalibrated (before) and original-scheme (after_old) ECE and NLL from saved predictions.
3. Supports a 100-example fold-0 sanity check against saved test predictions (--mode check).
4. Scores the inner validation split of each fold k (excluding the 8 prompt examples themselves) using
   fold k's exact saved shots_idx, SYSTEM prompt, user_msg, and Ollama parameters (think=False,
   temperature=0, seed=0, num_predict=1), fits T on those clean validation predictions, and applies T
   to the saved test predictions of fold k (--mode run). Results and checkpoints are saved after every fold.
5. Provides an offline self-test with synthetic responses (--mode self-test) that validates the full
   pipeline and checkpoint resume without touching real results or calling Ollama.
"""
import argparse
import hashlib
import json
import math
import os
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from jise.common import (
    N_FOLDS,
    RES,
    SPLIT_SEED,
    group_folds,
    inner_val_split,
    load_groups,
    run_info,
    save_json,
)
from jise.label_check import oof_p1
from jise.llm_ollama import SYSTEM, URL as DEFAULT_OLLAMA_URL, user_msg
from jise.metrics import apply_temperature, ece, fit_temperature

TEXT = 'title_desc_masked'
SHOTS = 4
DEFAULT_MODELS = ('qwen2.5:7b-instruct', 'qwen3:8b')
PRED_DIR = RES / 'groups' / 'preds' / TEXT / 'llm'
DEFAULT_OUT = RES / 'revision_r1' / 'calibration'


def model_tag(model_name, shots=SHOTS):
    return f'{model_name.replace(":", "-")}_{shots}shot'


def p1_to_logits(p1):
    p1 = np.asarray(p1, dtype=float)
    logit = np.log(np.clip(p1, 1e-12, 1.0)) - np.log(np.clip(1.0 - p1, 1e-12, 1.0))
    return np.stack([np.zeros_like(logit), np.clip(logit, -30.0, 30.0)], axis=1)


def eval_probs(p, y):
    return {
        'ece': float(ece(p, y)),
        'nll': float(log_loss(y, np.clip(p, 1e-7, 1.0 - 1e-7), labels=[0, 1])),
    }


def ask_ollama(model, messages, seed=0, url=DEFAULT_OLLAMA_URL, timeout=300):
    """Query Ollama /api/chat with identical decoding settings to jise.llm_ollama.ask."""
    body = {
        'model': model,
        'messages': messages,
        'stream': False,
        'think': False,
        'logprobs': True,
        'top_logprobs': 10,
        'options': {'temperature': 0, 'seed': seed, 'num_predict': 1},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    ans = d['message']['content'].strip()
    p1 = None
    lp = d.get('logprobs')
    if lp:
        top = {t['token'].strip(): t['logprob'] for t in lp[0].get('top_logprobs', [])}
        if '0' in top or '1' in top:
            a, b = math.exp(top.get('0', -50.0)), math.exp(top.get('1', -50.0))
            p1 = b / (a + b)
    return ans, p1


def build_fewshot_messages(g, y, shots_idx):
    msgs = [{'role': 'system', 'content': SYSTEM}]
    for idx in shots_idx:
        i = int(idx)
        msgs.append({'role': 'user', 'content': user_msg(g['text'].iloc[i])})
        msgs.append({'role': 'assistant', 'content': str(int(y[i]))})
    return msgs


def load_saved_fold(tag, k, pred_dir=PRED_DIR):
    path = Path(pred_dir) / f'{tag}_f{k}.npz'
    if not path.exists():
        raise FileNotFoundError(f'Missing saved predictions: {path}')
    with np.load(path) as z:
        return {key: z[key].copy() for key in z.files}


def precompute_val_splits(g, fold):
    """Compute outer test and inner validation indices once per fold (StratifiedGroupKFold is expensive)."""
    splits = {}
    for k in range(N_FOLDS):
        te = np.where(fold == k)[0]
        trf = np.where(fold != k)[0]
        _, va_rel = inner_val_split(g.iloc[trf], SPLIT_SEED + k)
        va = trf[va_rel]
        splits[k] = (te, trf, va)
    return splits


def get_fold_splits(g, fold, k, shots_idx, splits=None):
    if splits is not None:
        te, trf, va = splits[k]
    else:
        te = np.where(fold == k)[0]
        trf = np.where(fold != k)[0]
        _, va_rel = inner_val_split(g.iloc[trf], SPLIT_SEED + k)
        va = trf[va_rel]
    shots_idx = np.asarray(shots_idx, dtype=int)

    # Safety invariants: shots must come strictly from training folds and never share dup_group with test.
    if np.isin(shots_idx, te).any():
        raise ValueError(f'Fold {k}: shots_idx intersects test fold!')
    dup = g['dup_group'].values
    if np.intersect1d(dup[shots_idx], dup[te]).size > 0:
        raise ValueError(f'Fold {k}: shots_idx shares dup_group with test fold!')

    in_va_mask = np.isin(va, shots_idx)
    va_clean = va[~in_va_mask]
    return te, trf, va, va_clean, int(in_va_mask.sum())


def compute_overlap_audit(g, fold, models, pred_dir=PRED_DIR, splits=None):
    """Audit how often test-fold-k examples appeared in validation prompts in the old stats_tests.py scheme."""
    if splits is None:
        splits = precompute_val_splits(g, fold)
    by_fold_rows = []
    summary_rows = []
    for model_name in models:
        tag = model_tag(model_name)
        shots_by_fold = {k: load_saved_fold(tag, k, pred_dir)['shots_idx'].astype(int) for k in range(N_FOLDS)}
        model_rows = []
        for k in range(N_FOLDS):
            te, _, va, va_clean, n_shots_in_va = get_fold_splits(g, fold, k, shots_by_fold[k], splits=splits)
            te_set = set(te.tolist())
            va_folds = fold[va]

            leaked_src_folds = 0
            val_items_with_leaked_prompt = 0
            shot_occurrences_from_test_fold = 0
            unique_test_shots = set()
            per_src_counts = []

            for j in range(N_FOLDS):
                if j == k:
                    continue
                n_va_j = int((va_folds == j).sum())
                ov = [int(s) for s in shots_by_fold[j] if int(s) in te_set]
                per_src_counts.append(f'f{j}:{len(ov)}')
                if ov:
                    leaked_src_folds += 1
                    val_items_with_leaked_prompt += n_va_j
                    shot_occurrences_from_test_fold += len(ov)
                    unique_test_shots.update(ov)

            row = {
                'model': tag,
                'test_fold': k,
                'n_test': int(len(te)),
                'n_va_old': int(len(va)),
                'n_shots_in_va_excluded': n_shots_in_va,
                'n_va_clean': int(len(va_clean)),
                'neighbor_prompts_total': N_FOLDS - 1,
                'neighbor_prompts_with_test_example': leaked_src_folds,
                'val_items_with_leaked_prompt': val_items_with_leaked_prompt,
                'val_items_leaked_frac': val_items_with_leaked_prompt / len(va),
                'test_shot_occurrences_in_neighbor_prompts': shot_occurrences_from_test_fold,
                'unique_test_examples_in_neighbor_prompts': len(unique_test_shots),
                'leaked_shots_by_source_fold': ';'.join(per_src_counts),
            }
            by_fold_rows.append(row)
            model_rows.append(row)

        mdf = pd.DataFrame(model_rows)
        summary_rows.append({
            'model': tag,
            'n_folds': N_FOLDS,
            'total_va_old': int(mdf['n_va_old'].sum()),
            'total_shots_in_va_excluded': int(mdf['n_shots_in_va_excluded'].sum()),
            'total_va_clean': int(mdf['n_va_clean'].sum()),
            'total_neighbor_prompts': int(mdf['neighbor_prompts_total'].sum()),
            'total_neighbor_prompts_with_test_example': int(mdf['neighbor_prompts_with_test_example'].sum()),
            'total_val_items_with_leaked_prompt': int(mdf['val_items_with_leaked_prompt'].sum()),
            'overall_val_items_leaked_frac': float(
                mdf['val_items_with_leaked_prompt'].sum() / mdf['n_va_old'].sum()
            ),
            'total_test_shot_occurrences': int(mdf['test_shot_occurrences_in_neighbor_prompts'].sum()),
            'sum_unique_test_examples_across_folds': int(mdf['unique_test_examples_in_neighbor_prompts'].sum()),
        })
    return pd.DataFrame(by_fold_rows), pd.DataFrame(summary_rows)


def checkpoint_path(cache_dir, tag, k):
    return Path(cache_dir) / f'val_cal_{tag}_f{k}.npz'


def load_valid_checkpoint(path, expected_va_clean, expected_shots_idx):
    if not path.exists():
        return None
    with np.load(path) as z:
        if not np.array_equal(z['va_idx'], expected_va_clean):
            return None
        if not np.array_equal(z['shots_idx'], expected_shots_idx):
            return None
        return {key: z[key].copy() for key in z.files}


def save_checkpoint_atomic(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def build_calibration_tables(g, y, fold, models, cache_dir, pred_dir=PRED_DIR, splits=None):
    """Assemble per-fold and summary tables combining before, old, and available fixed checkpoints."""
    if splits is None:
        splits = precompute_val_splits(g, fold)
    rows = []
    for model_name in models:
        tag = model_tag(model_name)
        p1_oof = oof_p1('llm', tag, 0, len(g))
        L_oof = p1_to_logits(p1_oof)

        for k in range(N_FOLDS):
            saved = load_saved_fold(tag, k, pred_dir)
            shots_idx = saved['shots_idx'].astype(int)
            te, _, va, va_clean, n_shots_in_va = get_fold_splits(g, fold, k, shots_idx, splits=splits)
            if not np.array_equal(saved['te_idx'], te):
                raise ValueError(f'{tag} fold {k}: te_idx mismatch with group_folds')

            L_te = p1_to_logits(saved['p1'])
            y_te = y[te]

            # Before calibration
            p_before = apply_temperature(L_te, 1.0)
            m_before = eval_probs(p_before, y_te)

            # Old scheme (exact reproduction of stats_tests.py)
            T_old = fit_temperature(L_oof[va], y[va])
            p_after_old = apply_temperature(L_te, T_old)
            m_after_old = eval_probs(p_after_old, y_te)

            # Fixed scheme (loaded from checkpoint if available)
            ckpt = load_valid_checkpoint(checkpoint_path(cache_dir, tag, k), va_clean, shots_idx)
            if ckpt is not None:
                p1_va = ckpt['p1'].astype(float)
                hard_va = ckpt['hard'].astype(int)
                valid = np.isfinite(p1_va)
                if not valid.any():
                    raise ValueError(f'{tag} fold {k}: checkpoint has no finite p1 values')
                L_va = p1_to_logits(p1_va[valid])
                T_fixed = fit_temperature(L_va, y[va_clean][valid])
                p_after_fixed = apply_temperature(L_te, T_fixed)
                m_after_fixed = eval_probs(p_after_fixed, y_te)
                ece_fixed = m_after_fixed['ece']
                nll_fixed = m_after_fixed['nll']
                val_invalid = int((hard_va < 0).sum())
                val_with_prob = int(valid.sum())
                status = 'done'
            else:
                T_fixed = np.nan
                ece_fixed = np.nan
                nll_fixed = np.nan
                val_invalid = np.nan
                val_with_prob = np.nan
                status = 'pending_gpu'

            rows.append({
                'model': tag,
                'fold': k,
                'n_test': int(len(te)),
                'n_va_old': int(len(va)),
                'n_shots_in_va_excluded': n_shots_in_va,
                'n_va_clean': int(len(va_clean)),
                'ece_before': m_before['ece'],
                'nll_before': m_before['nll'],
                'T_old': T_old,
                'ece_after_old': m_after_old['ece'],
                'nll_after_old': m_after_old['nll'],
                'T_fixed': T_fixed,
                'ece_after_fixed': ece_fixed,
                'nll_after_fixed': nll_fixed,
                'val_with_prob_fixed': val_with_prob,
                'val_invalid_fixed': val_invalid,
                'status': status,
            })

    by_fold = pd.DataFrame(rows)

    metric_cols = [
        'ece_before',
        'nll_before',
        'T_old',
        'ece_after_old',
        'nll_after_old',
        'T_fixed',
        'ece_after_fixed',
        'nll_after_fixed',
    ]
    summary_rows = []
    for model_name in models:
        tag = model_tag(model_name)
        sub = by_fold[by_fold['model'] == tag]
        n_done = int((sub['status'] == 'done').sum())
        srow = {
            'model': tag,
            'n_folds': int(len(sub)),
            'n_folds_fixed': n_done,
            'total_va_clean': int(sub['n_va_clean'].sum()),
        }
        for col in metric_cols:
            vals = sub[col].dropna()
            if col.endswith('_fixed') and n_done < N_FOLDS:
                srow[f'{col}_mean'] = np.nan
                srow[f'{col}_std'] = np.nan
            else:
                srow[f'{col}_mean'] = float(vals.mean()) if len(vals) else np.nan
                srow[f'{col}_std'] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        summary_rows.append(srow)
    summary = pd.DataFrame(summary_rows)
    return by_fold, summary


def write_outputs(out_dir, audit_by_fold, audit_summary, cal_by_fold, cal_summary, extra_info=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_by_fold.to_csv(out_dir / 'overlap_audit_by_fold.csv', index=False)
    audit_summary.to_csv(out_dir / 'overlap_audit_summary.csv', index=False)
    cal_by_fold.to_csv(out_dir / 'calibration_by_fold.csv', index=False)
    cal_summary.to_csv(out_dir / 'calibration_summary.csv', index=False)
    info = {
        'text': TEXT,
        'shots_per_class': SHOTS,
        'think': False,
        'system_prompt': SYSTEM,
        'user_msg_template': 'Сообщество:\n{text[:1500]}\n\nОтвет (0 или 1):',
        'n_folds_done': int((cal_by_fold['status'] == 'done').sum()),
        'n_folds_total': int(len(cal_by_fold)),
        'total_val_queries': int(cal_by_fold['n_va_clean'].sum()),
    }
    if extra_info:
        info.update(extra_info)
    save_json(run_info(info), out_dir / 'info.json')


def run_sanity_check(g, y, fold, models, out_dir, limit=100, scorer=None, url=DEFAULT_OLLAMA_URL, pred_dir=PRED_DIR):
    """Score first `limit` test examples of fold 0 and compare p1/hard with saved predictions."""
    if scorer is None:
        scorer = lambda model, msgs: ask_ollama(model, msgs, seed=0, url=url)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for model_name in models:
        tag = model_tag(model_name)
        saved = load_saved_fold(tag, 0, pred_dir)
        shots_idx = saved['shots_idx'].astype(int)
        te_idx = saved['te_idx'][:limit].astype(int)
        saved_p1 = saved['p1'][:limit].astype(float)
        saved_hard = saved['hard'][:limit].astype(int)
        base_msgs = build_fewshot_messages(g, y, shots_idx)

        t0 = time.time()
        new_hard = []
        new_p1 = []
        for i in te_idx:
            ans, p = scorer(model_name, base_msgs + [{'role': 'user', 'content': user_msg(g['text'].iloc[int(i)])}])
            new_hard.append(1 if ans.startswith('1') else 0 if ans.startswith('0') else -1)
            new_p1.append(np.nan if p is None else float(p))
        new_hard = np.asarray(new_hard, dtype=int)
        new_p1 = np.asarray(new_p1, dtype=float)
        valid = np.isfinite(new_p1) & np.isfinite(saved_p1)
        diffs = np.abs(new_p1[valid] - saved_p1[valid])
        res = {
            'model': tag,
            'fold': 0,
            'n_checked': int(len(te_idx)),
            'n_valid_p1': int(valid.sum()),
            'n_invalid_hard': int((new_hard < 0).sum()),
            'hard_agreement': float((new_hard == saved_hard).mean()),
            'max_abs_diff_p1': float(diffs.max()) if diffs.size else None,
            'mean_abs_diff_p1': float(diffs.mean()) if diffs.size else None,
            'median_abs_diff_p1': float(np.median(diffs)) if diffs.size else None,
            'elapsed_sec': round(time.time() - t0, 2),
        }
        results[tag] = res
        print(
            f"[check] {tag} f0 (n={res['n_checked']}): "
            f"hard_agree={res['hard_agreement']:.4f}, "
            f"max_diff={res['max_abs_diff_p1']:.6f}, "
            f"mean_diff={res['mean_abs_diff_p1']:.6f} ({res['elapsed_sec']}s)",
            flush=True,
        )
    save_json(run_info({'check_limit': limit, 'results': results}), out_dir / 'sanity_check_f0.json')
    return results


def run_calibration(
    g,
    y,
    fold,
    models,
    out_dir,
    cache_dir,
    folds=None,
    overwrite=False,
    scorer=None,
    url=DEFAULT_OLLAMA_URL,
    pred_dir=PRED_DIR,
    extra_info=None,
    splits=None,
):
    if scorer is None:
        scorer = lambda model, msgs: ask_ollama(model, msgs, seed=0, url=url)
    if splits is None:
        splits = precompute_val_splits(g, fold)
    target_folds = list(range(N_FOLDS)) if folds is None else list(folds)
    audit_by_fold, audit_summary = compute_overlap_audit(g, fold, models, pred_dir=pred_dir, splits=splits)

    for model_name in models:
        tag = model_tag(model_name)
        for k in target_folds:
            saved = load_saved_fold(tag, k, pred_dir)
            shots_idx = saved['shots_idx'].astype(int)
            _, _, _, va_clean, _ = get_fold_splits(g, fold, k, shots_idx, splits=splits)
            cpath = checkpoint_path(cache_dir, tag, k)
            if not overwrite and load_valid_checkpoint(cpath, va_clean, shots_idx) is not None:
                print(f'[resume] {tag} fold {k}: loaded existing checkpoint {cpath}', flush=True)
                continue

            base_msgs = build_fewshot_messages(g, y, shots_idx)
            t0 = time.time()
            ans_list = []
            p1_list = []
            for pos, i in enumerate(va_clean, start=1):
                a, p = scorer(
                    model_name,
                    base_msgs + [{'role': 'user', 'content': user_msg(g['text'].iloc[int(i)])}],
                )
                ans_list.append(a)
                p1_list.append(np.nan if p is None else float(p))
                if pos % 200 == 0 or pos == len(va_clean):
                    print(
                        f'[run] {tag} fold {k}: {pos}/{len(va_clean)} ({time.time() - t0:.1f}s)',
                        flush=True,
                    )
            hard = np.array(
                [1 if a.startswith('1') else 0 if a.startswith('0') else -1 for a in ans_list],
                dtype=int,
            )
            p1_arr = np.asarray(p1_list, dtype=float)
            save_checkpoint_atomic(
                cpath,
                va_idx=va_clean,
                y_va=y[va_clean],
                hard=hard,
                p1=p1_arr,
                shots_idx=shots_idx,
            )
            cal_by_fold, cal_summary = build_calibration_tables(
                g, y, fold, models, cache_dir=cache_dir, pred_dir=pred_dir, splits=splits
            )
            write_outputs(out_dir, audit_by_fold, audit_summary, cal_by_fold, cal_summary, extra_info=extra_info)
            row = cal_by_fold[(cal_by_fold['model'] == tag) & (cal_by_fold['fold'] == k)].iloc[0]
            print(
                f"[saved] {tag} fold {k}: T_fixed={row['T_fixed']:.4f}, "
                f"ece_fixed={row['ece_after_fixed']:.4f}, nll_fixed={row['nll_after_fixed']:.4f}",
                flush=True,
            )

    cal_by_fold, cal_summary = build_calibration_tables(
        g, y, fold, models, cache_dir=cache_dir, pred_dir=pred_dir, splits=splits
    )
    write_outputs(out_dir, audit_by_fold, audit_summary, cal_by_fold, cal_summary, extra_info=extra_info)
    return cal_by_fold, cal_summary


def run_self_test(g, y, fold, models, pred_dir=PRED_DIR):
    """Verify end-to-end logic, sanity check, and checkpoint resume using deterministic synthetic responses."""
    splits = precompute_val_splits(g, fold)
    # Build a deterministic mock scorer keyed by (model, user_message) that returns overconfident
    # synthetic probabilities (without ever calling Ollama or modifying real results).
    call_counter = {'n': 0}
    text_to_label = {user_msg(g['text'].iloc[i]): int(y[i]) for i in range(len(g))}

    def mock_scorer(model_name, msgs):
        call_counter['n'] += 1
        query = msgs[-1]['content']
        true_y = text_to_label[query]
        digest = hashlib.md5(f'{model_name}|{query}'.encode('utf-8')).digest()
        seed_val = int.from_bytes(digest[:4], 'little')
        rng = np.random.default_rng(seed_val)
        # Overconfident synthetic logit so temperature scaling yields T > 1
        scale = 4.0 if 'qwen2.5' in model_name else 6.0
        is_correct = rng.random() < 0.93
        pred_y = true_y if is_correct else (1 - true_y)
        raw_logit = (scale + rng.normal(0.0, 0.8)) * (1.0 if pred_y == 1 else -1.0)
        p1 = float(1.0 / (1.0 + math.exp(-raw_logit)))
        return str(pred_y), p1

    with tempfile.TemporaryDirectory(prefix='jise_r1_cal_test_') as tmp:
        tmp_out = Path(tmp) / 'out'
        tmp_cache = tmp_out / 'cache'

        # 1. Sanity check mode with mock scorer
        chk = run_sanity_check(g, y, fold, models, out_dir=tmp_out, limit=25, scorer=mock_scorer, pred_dir=pred_dir)
        assert (tmp_out / 'sanity_check_f0.json').exists()
        for model_name in models:
            tag = model_tag(model_name)
            assert chk[tag]['n_checked'] == 25
            assert chk[tag]['n_valid_p1'] == 25

        # 2. Partial run (folds 0, 1, 2) -> verify partial checkpoints and pending status for 3, 4
        call_counter['n'] = 0
        bf_part, sum_part = run_calibration(
            g, y, fold, models, out_dir=tmp_out, cache_dir=tmp_cache,
            folds=[0, 1, 2], scorer=mock_scorer, pred_dir=pred_dir,
            extra_info={'mode': 'self-test'}, splits=splits,
        )
        calls_part1 = call_counter['n']
        expected_part1 = int(bf_part[bf_part['fold'].isin([0, 1, 2])]['n_va_clean'].sum())
        assert calls_part1 == expected_part1, f'Expected {expected_part1} calls, got {calls_part1}'
        assert (bf_part['status'] == 'done').sum() == 6
        assert (bf_part['status'] == 'pending_gpu').sum() == 4
        assert sum_part['T_fixed_mean'].isna().all()

        # 3. Resume full run (folds 0..4) -> folds 0,1,2 must be reused with 0 new calls
        call_counter['n'] = 0
        bf_full, sum_full = run_calibration(
            g, y, fold, models, out_dir=tmp_out, cache_dir=tmp_cache,
            folds=None, scorer=mock_scorer, pred_dir=pred_dir,
            extra_info={'mode': 'self-test'}, splits=splits,
        )
        calls_part2 = call_counter['n']
        expected_part2 = int(bf_full[bf_full['fold'].isin([3, 4])]['n_va_clean'].sum())
        assert calls_part2 == expected_part2, f'Resume failed: expected {expected_part2} calls, got {calls_part2}'
        assert (bf_full['status'] == 'done').all()
        assert sum_full['T_fixed_mean'].notna().all()
        assert sum_full['ece_after_fixed_mean'].notna().all()
        assert sum_full['nll_after_fixed_mean'].notna().all()

        # 4. Second full run -> 0 new calls, exact identical results
        call_counter['n'] = 0
        bf_rerun, sum_rerun = run_calibration(
            g, y, fold, models, out_dir=tmp_out, cache_dir=tmp_cache,
            folds=None, scorer=mock_scorer, pred_dir=pred_dir,
            extra_info={'mode': 'self-test'}, splits=splits,
        )
        assert call_counter['n'] == 0, f'Expected 0 calls on full resume, got {call_counter["n"]}'
        pd.testing.assert_frame_equal(bf_full, bf_rerun)
        pd.testing.assert_frame_equal(sum_full, sum_rerun)

        print(
            f'[self-test] PASSED: check(n=25), partial({calls_part1} calls), '
            f'resume({calls_part2} calls), idempotent rerun(0 calls).',
            flush=True,
        )
        print(sum_full[['model', 'n_folds_fixed', 'T_old_mean', 'T_fixed_mean', 'ece_before_mean', 'ece_after_old_mean', 'ece_after_fixed_mean', 'nll_before_mean', 'nll_after_old_mean', 'nll_after_fixed_mean']].to_markdown(index=False, floatfmt='.4f'))


def main():
    ap = argparse.ArgumentParser(description='Leakage-free 4-shot LLM temperature scaling (Revision R1, 4.1).')
    ap.add_argument(
        '--mode',
        choices=('audit', 'check', 'run', 'self-test'),
        default='audit',
        help='audit: CPU-only overlap audit + baseline/old tables; check: 100-item f0 Ollama sanity check; '
             'run: full resumable Ollama calibration; self-test: offline mock + resume test in temp dir.',
    )
    ap.add_argument('--models', default=','.join(DEFAULT_MODELS))
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--cache-dir', type=Path, default=None)
    ap.add_argument('--url', default=DEFAULT_OLLAMA_URL)
    ap.add_argument('--check-limit', type=int, default=100)
    ap.add_argument('--folds', default=None, help='Optional comma-separated fold indices for --mode run (e.g. 0,1)')
    ap.add_argument('--overwrite', action='store_true', help='Ignore existing checkpoints in --mode run')
    args = ap.parse_args()

    models = tuple(m.strip() for m in args.models.split(',') if m.strip())
    cache_dir = args.cache_dir if args.cache_dir is not None else (args.out_dir / 'cache')

    g = load_groups(TEXT)
    y = g['label'].values
    fold = group_folds(g)

    if args.mode == 'audit':
        splits = precompute_val_splits(g, fold)
        audit_by_fold, audit_summary = compute_overlap_audit(g, fold, models, splits=splits)
        cal_by_fold, cal_summary = build_calibration_tables(g, y, fold, models, cache_dir=cache_dir, splits=splits)
        write_outputs(
            args.out_dir,
            audit_by_fold,
            audit_summary,
            cal_by_fold,
            cal_summary,
            extra_info={'mode': 'audit'},
        )
        print('=== Overlap Audit (Old Scheme) ===')
        print(audit_summary.to_markdown(index=False, floatfmt='.4f'))
        print('\n=== Calibration Summary (Before / After Old / After Fixed) ===')
        print(cal_summary.to_markdown(index=False, floatfmt='.4f'))
    elif args.mode == 'check':
        run_sanity_check(g, y, fold, models, out_dir=args.out_dir, limit=args.check_limit, url=args.url)
    elif args.mode == 'run':
        folds = [int(x) for x in args.folds.split(',')] if args.folds is not None else None
        _, cal_summary = run_calibration(
            g, y, fold, models,
            out_dir=args.out_dir,
            cache_dir=cache_dir,
            folds=folds,
            overwrite=args.overwrite,
            url=args.url,
            extra_info={'mode': 'run', 'ollama_url': args.url},
        )
        print('\n=== Calibration Summary ===')
        print(cal_summary.to_markdown(index=False, floatfmt='.4f'))
    elif args.mode == 'self-test':
        run_self_test(g, y, fold, models)


if __name__ == '__main__':
    main()
