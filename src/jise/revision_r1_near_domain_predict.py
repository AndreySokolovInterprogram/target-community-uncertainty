"""Revision R1 (Reviewer 2, item 2.1): predictions of the six audited models on the near-domain sample.

Every model is refitted with the published protocol (same outer folds, inner validation, seeds, settings)
and scores the external texts, which are not in the training data. No manual labels are read here.
Decision rule, fixed before the run: class 1 if P(1) >= 0.5; seeds of one fold are averaged (5-model
ensemble); accuracy is computed per fold model and averaged over the five folds.
Run from the repository root with PYTHONPATH=src. Finished parts are skipped, so the run can be resumed.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from jise.common import RES, N_FOLDS, SPLIT_SEED, MODEL_SEEDS, load_groups, group_folds, inner_val_split, norm_text
from jise.query_terms import mask_text

TEXT = 'title_desc_masked'
REF = RES / 'groups' / 'preds' / TEXT
OUT = RES / 'revision_r1' / 'near_domain' / 'preds'


def data(path):
    g = load_groups(TEXT)
    x = pd.read_csv(path, keep_default_na=False, encoding='utf-8-sig')
    assert len(x) == 240 and x.near_id.is_unique
    new = (x.title.astype(str) + '\n' + x.description.astype(str)).str.strip().map(mask_text).str.strip().values
    full = load_groups('title_desc')
    seen = set(full.dup_key)
    n = sum(norm_text(f'{a}\n{b}'.strip()) in seen for a, b in zip(x.title, x.description))
    print(f'training rows {len(g)}, near-domain {len(new)}, exact text overlap {n}', flush=True)
    assert len(g) == 11612 and n == 0
    return g, group_folds(g), g.label.values, new, x.near_id.values


def split(g, fold, k):
    te = np.where(fold == k)[0]; trf = np.where(fold != k)[0]
    a, b = inner_val_split(g.iloc[trf], SPLIT_SEED + k)
    return trf[a], trf[b], te


def save(name, k, s, p_new, p_te, te, ids, y, ref, t0, prob=True):
    """Store the predictions and compare the refitted model with the published one on the test fold."""
    acc = float(((p_te >= .5).astype(int) == y[te]).mean())
    r = np.load(ref)
    assert (r['te_idx'] == te).all(), 'folds differ from the published ones'
    p_ref = r['p1'] if 'p1' in r.files else r['p_te'][:, 1]
    info = dict(model=name, fold=k, seed=s, test_acc=acc, published_test_acc=float(((p_ref >= .5).astype(int) == y[te]).mean()),
                test_answers_equal=float(((p_ref >= .5) == (p_te >= .5)).mean()), sec=time.time() - t0)
    f = OUT / f'{name}_f{k}_s{s}.npz'
    tmp = f.with_name('tmp_' + f.name)
    np.savez_compressed(tmp, near_id=ids, p1=p_new); tmp.replace(f)
    f.with_suffix('.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def done(name, k, s):
    return (OUT / f'{name}_f{k}_s{s}.npz').exists()


def linear(name, D):
    from jise.tfidf_lr import C_GRID, lr, tfidf_features
    g, fold, y, new, ids = D
    E = None
    for k in range(N_FOLDS):
        if done(name, k, 0): continue
        if name == 'e5base_lr' and E is None:
            E = encode(np.r_[g.text.values, new])
        t0 = time.time(); tr, va, te = split(g, fold, k)
        if E is None:
            t = g.text.values
            Xtr, (Xva, Xte, Xn) = tfidf_features(t[tr], [t[va], t[te], new])
        else:
            Xtr, Xva, Xte, Xn = E[tr], E[va], E[te], E[len(y):]
        C = max(C_GRID, key=lambda c: (lr(c).fit(Xtr, y[tr]).predict(Xva) == y[va]).mean())
        m = lr(C).fit(Xtr, y[tr])
        save(name, k, 0, m.predict_proba(Xn)[:, 1], m.predict_proba(Xte)[:, 1], te, ids, y, REF / 'classic' / f'{name}_f{k}_s0.npz', t0)


def encode(texts):
    import torch
    from sentence_transformers import SentenceTransformer
    from jise.embed import MODELS
    torch.manual_seed(0)
    hf, prefix = MODELS['e5base']
    m = SentenceTransformer(hf, device='cuda' if torch.cuda.is_available() else 'cpu'); m.max_seq_length = 256
    E = m.encode([prefix + t for t in texts], batch_size=32, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    del m; torch.cuda.empty_cache()
    return E


def cnn(D):
    from jise import keras_nn as K
    from sklearn.utils.class_weight import compute_class_weight
    K.tf.config.experimental.enable_op_determinism()
    g, fold, y, new, ids = D; t = g.text.values
    for k in range(N_FOLDS):
        if all(done('cnn', k, s) for s in MODEL_SEEDS): continue
        tr, va, te = split(g, fold, k)
        xtr, (xva, xte, xn), _, _ = K.encode(t[tr], [t[va], t[te], new])
        cw = compute_class_weight('balanced', classes=np.array([0, 1]), y=y[tr])
        for s in MODEL_SEEDS:
            if done('cnn', k, s): continue
            t0 = time.time()
            r = K.fit_predict('cnn', s, xtr, y[tr], xva, y[va], np.concatenate([xte, xn]), {0: cw[0], 1: cw[1]})
            p = r['p_te'][:, 1]
            save('cnn', k, s, p[len(te):], p[:len(te)], te, ids, y, REF / 'keras' / f'cnn_f{k}_s{s}.npz', t0)


def finetuned(D):
    """Training loop copied from finetune.py (e5base settings unchanged), without MC dropout."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    from jise.finetune import CFG, batches, predict
    assert torch.cuda.is_available(), 'GPU required'
    dev = 'cuda'; c = CFG['e5base']; g, fold, y, new, ids = D
    texts = np.array([c['prefix'] + t for t in g.text]); tn = np.array([c['prefix'] + t for t in new])
    tok = AutoTokenizer.from_pretrained(c['hf'])
    for s in MODEL_SEEDS:                    # seed by seed, so that a stopped run still has complete folds
        for k in range(N_FOLDS):
            if done('ft_e5base', k, s): continue
            tr, va, te = split(g, fold, k)
            dva = batches(tok, texts[va], y[va], 64, False, 0); dte = batches(tok, texts[te], y[te], 64, False, 0)
            dn = batches(tok, tn, np.zeros(len(tn), int), 64, False, 0)
            torch.manual_seed(s); np.random.seed(s)
            model = AutoModelForSequenceClassification.from_pretrained(c['hf'], num_labels=2).to(dev)
            dtr = batches(tok, texts[tr], y[tr], c['bs'], True, s)
            opt = torch.optim.AdamW(model.parameters(), lr=c['lr'], weight_decay=0.01)
            steps = len(dtr) * c['epochs']
            sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
            scaler = torch.amp.GradScaler(enabled=True)
            w = torch.tensor(len(tr) / (2 * np.bincount(y[tr])), dtype=torch.float, device=dev)
            loss_fn = torch.nn.CrossEntropyLoss(weight=w); best, state = -1, None; t0 = time.time()
            for ep in range(c['epochs']):
                model.train()
                for b in dtr:
                    b = {kk: v.to(dev) for kk, v in b.items()}
                    with torch.autocast('cuda', dtype=torch.float16):
                        logits = model(input_ids=b['input_ids'], attention_mask=b['attention_mask']).logits
                    loss = loss_fn(logits.float(), b['labels'])
                    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
                acc = float((predict(model, dva, dev).argmax(1) == y[va]).mean())
                if acc > best:
                    best = acc; state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
            model.load_state_dict(state)
            save('ft_e5base', k, s, predict(model, dn, dev)[:, 1], predict(model, dte, dev)[:, 1], te, ids, y,
                 REF / 'transformers' / f'ft_e5base_f{k}_s{s}.npz', t0)
            del model, opt, state; torch.cuda.empty_cache()


def llm(tag, ollama_name, D, n_control=50):
    from jise.llm_ollama import SYSTEM, ask, user_msg
    g, fold, y, new, ids = D
    for k in range(N_FOLDS):
        if done(tag, k, 0): continue
        t0 = time.time(); r = np.load(REF / 'llm' / f'{tag}_f{k}.npz'); te = r['te_idx']
        assert (te == np.where(fold == k)[0]).all() and (fold[r['shots_idx']] != k).all()
        msgs = [{'role': 'system', 'content': SYSTEM}]
        for i in r['shots_idx']:             # the same demonstrations, in the same order
            msgs += [{'role': 'user', 'content': user_msg(g.text.values[i])}, {'role': 'assistant', 'content': str(y[i])}]
        score = lambda t: ask(ollama_name, msgs + [{'role': 'user', 'content': user_msg(t)}])
        ctrl = [score(g.text.values[i])[1] for i in te[:n_control]]
        ok = np.mean([(a is not None and a >= .5) == (b >= .5) for a, b in zip(ctrl, r['p1'][:n_control])])
        res = [score(t) for t in new]
        p = np.array([np.nan if a[1] is None else a[1] for a in res], float)
        hard = np.array([1 if a[0].startswith('1') else 0 if a[0].startswith('0') else -1 for a in res])
        np.savez_compressed(OUT / f'{tag}_f{k}_s0.npz', near_id=ids, p1=p, hard=hard)
        info = dict(model=tag, fold=k, control_equal=float(ok), n_control=n_control, no_prob=int(np.isnan(p).sum()),
                    invalid=int((hard < 0).sum()), sec=time.time() - t0)
        (OUT / f'{tag}_f{k}_s0.json').write_text(json.dumps(info, indent=1)); print(json.dumps(info), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True); ap.add_argument('--stage', required=True, choices=['tfidf', 'e5lr', 'cnn', 'ft', 'llm'])
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True); D = data(a.input)
    if a.stage == 'tfidf': linear('tfidf_lr', D)
    elif a.stage == 'e5lr': linear('e5base_lr', D)
    elif a.stage == 'cnn': cnn(D)
    elif a.stage == 'ft': finetuned(D)
    else:
        llm('qwen2.5-7b-instruct_4shot', 'qwen2.5:7b-instruct', D); llm('qwen3-8b_4shot', 'qwen3:8b', D)
    print('STAGE DONE', a.stage, flush=True)
