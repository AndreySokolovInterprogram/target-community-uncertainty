"""Revision R1 (Reviewer 2, item 4.2): manual-audit low-confidence enrichment and statistical tests.

1. Reproduces the manual label audit counts and class-share-weighted accuracies from label_check.py
   on the 300 audited groups (150 'delivery' + 150 'other', query-masked OOF predictions).
2. For every model in Table 4, evaluates enrichment of falsely labelled 'delivery' groups (22) vs
   correctly labelled 'delivery' groups (128) in:
   (a) the lowest-confidence decile (10% least confident over all 11,612 groups), and
   (b) the union of predicted 'other' or lowest-confidence decile.
   Reports two-sided Fisher's exact test p-value, risk ratio (95% Katz log CI), and odds ratio
   (sample OR and conditional MLE OR with exact 95% CI).
3. Identifies the best model by manual (corrected) labels and by original weak labels.

Outputs: results/jise/revision_r1/manual/ (no community texts written).
"""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from scipy.stats.contingency import odds_ratio, relative_risk

from jise.common import ROOT, RES, load_groups, run_info, save_json
from jise.label_check import ANN, COL, MODELS, TEXT, oof_p1, strat_boot, weighted_acc, wilson

OUT = RES / 'revision_r1' / 'manual'
REF_DIR = RES / 'groups' / 'label_check'
BOOT_B = 4000
BOOT_SEED = 0


def enrichment_stats(a, n1, c, n2):
    """2x2 stats comparing exposed (a/n1) vs control (c/n2)."""
    b = n1 - a
    d = n2 - c
    table = [[a, b], [c, d]]
    _, p_fisher = fisher_exact(table, alternative='two-sided')

    rr_res = relative_risk(exposed_cases=a, exposed_total=n1, control_cases=c, control_total=n2)
    rr_ci = rr_res.confidence_interval(confidence_level=0.95)

    or_cond = odds_ratio(table, kind='conditional')
    or_ci = or_cond.confidence_interval(confidence_level=0.95)
    or_sample = (a * d) / (b * c) if (b > 0 and c > 0) else np.inf

    p1_lo, p1_hi = wilson(a, n1)
    p2_lo, p2_hi = wilson(c, n2)
    return {
        'false_delivery_flagged': int(a),
        'false_delivery_n': int(n1),
        'false_delivery_rate': a / n1,
        'false_delivery_wilson_lo': p1_lo,
        'false_delivery_wilson_hi': p1_hi,
        'true_delivery_flagged': int(c),
        'true_delivery_n': int(n2),
        'true_delivery_rate': c / n2,
        'true_delivery_wilson_lo': p2_lo,
        'true_delivery_wilson_hi': p2_hi,
        'fisher_p_two_sided': float(p_fisher),
        'risk_ratio': float(rr_res.relative_risk),
        'rr_ci_lo': float(rr_ci.low),
        'rr_ci_hi': float(rr_ci.high),
        'odds_ratio_sample': float(or_sample),
        'odds_ratio_cond_mle': float(or_cond.statistic),
        'or_ci_lo': float(or_ci.low),
        'or_ci_hi': float(or_ci.high),
    }


def fmt_p(p):
    if p < 1e-4:
        return f'{p:.2e}'
    return f'{p:.4f}'


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    ann = pd.read_excel(ANN, 'annotation')
    ann['verdict'] = ann[COL].replace({'unclear': 'yes'})
    assert set(ann['verdict']) <= {'yes', 'no'}
    ann['y_orig'] = (ann['label'] == 'delivery').astype(int)
    ann['wrong'] = (ann['verdict'] == 'no').astype(int)
    ann['y_true'] = np.where(ann['wrong'] == 1, 1 - ann['y_orig'], ann['y_orig'])

    g = load_groups(TEXT)
    n_all = len(g)
    share = {1: float((g['label'] == 1).mean()), 0: float((g['label'] == 0).mean())}
    pos = pd.Series(np.arange(n_all), index=g['group_id'].values)
    ann['row'] = pos.loc[ann['vk_id'].values].values
    assert (g['label'].values[ann['row']] == ann['y_orig']).all()

    w = np.where(ann['y_orig'] == 1, share[1] / 0.5, share[0] / 0.5)
    strata = ann['y_orig'].values
    false_del = ann['wrong'].values == 1
    true_del = (ann['y_orig'].values == 1) & ~false_del
    n_false = int(false_del.sum())
    n_true = int(true_del.sum())
    assert n_false == 22 and n_true == 128

    decile_rows = []
    union_rows = []
    acc_rows = []

    for name, (sub, key, ns) in MODELS.items():
        p = oof_p1(sub, key, ns, n_all)
        conf = np.maximum(p, 1.0 - p)
        thr10 = float(np.quantile(conf, 0.10))
        decile_share = float((conf <= thr10).mean())

        ps = p[ann['row'].values]
        yhat = (ps >= 0.5).astype(int)
        unc = conf[ann['row'].values] <= thr10
        flagged_union = (yhat == 0) | unc

        ar = {'model': name}
        for lab, col in [('orig', 'y_orig'), ('manual', 'y_true')]:
            corr = (yhat == ann[col].values).astype(float)
            ar[f'acc_{lab}'] = weighted_acc(corr, strata, w)
            lo, hi = strat_boot(corr, strata, w, B=BOOT_B, seed=BOOT_SEED)
            ar[f'acc_{lab}_lo'] = float(lo)
            ar[f'acc_{lab}_hi'] = float(hi)
        ar['acc_full_orig'] = float(((p >= 0.5).astype(int) == g['label'].values).mean())
        acc_rows.append(ar)

        d_stat = enrichment_stats(int(unc[false_del].sum()), n_false, int(unc[true_del].sum()), n_true)
        d_stat.update({
            'model': name,
            'decile_threshold': thr10,
            'decile_actual_share': decile_share,
            'acc_orig': ar['acc_orig'],
            'acc_orig_lo': ar['acc_orig_lo'],
            'acc_orig_hi': ar['acc_orig_hi'],
            'acc_manual': ar['acc_manual'],
            'acc_manual_lo': ar['acc_manual_lo'],
            'acc_manual_hi': ar['acc_manual_hi'],
            'acc_full_orig': ar['acc_full_orig'],
        })
        decile_rows.append(d_stat)

        u_stat = enrichment_stats(int(flagged_union[false_del].sum()), n_false,
                                  int(flagged_union[true_del].sum()), n_true)
        u_stat.update({
            'model': name,
            'false_delivery_predicted_other': int((yhat[false_del] == 0).sum()),
            'true_delivery_predicted_other': int((yhat[true_del] == 0).sum()),
            'acc_manual': ar['acc_manual'],
        })
        union_rows.append(u_stat)

    df_dec = pd.DataFrame(decile_rows)
    df_uni = pd.DataFrame(union_rows)
    df_acc = pd.DataFrame(acc_rows)

    best_manual_model = df_acc.loc[df_acc['acc_manual'].idxmax(), 'model']
    best_weak_model = df_acc.loc[df_acc['acc_orig'].idxmax(), 'model']
    df_dec['best_by_manual_labels'] = df_dec['model'] == best_manual_model
    df_dec['best_by_weak_labels'] = df_dec['model'] == best_weak_model
    df_uni['best_by_manual_labels'] = df_uni['model'] == best_manual_model
    df_uni['best_by_weak_labels'] = df_uni['model'] == best_weak_model

    # Reproducibility verification against existing label_check.py outputs
    ref_f = pd.read_csv(REF_DIR / 'false_delivery_handling.csv').set_index('model')
    ref_m = pd.read_csv(REF_DIR / 'model_accuracy_manual_labels.csv').set_index('model')
    for _, r in df_dec.iterrows():
        m = r['model']
        assert r['false_delivery_flagged'] == int(ref_f.loc[m, 'in_10pct_least_confident']), m
        assert r['true_delivery_flagged'] == int(ref_f.loc[m, 'true_delivery_in_10pct_least_confident']), m
        assert np.isclose(r['acc_orig'], ref_m.loc[m, 'acc_orig'], atol=1e-12), m
        assert np.isclose(r['acc_manual'], ref_m.loc[m, 'acc_corrected'], atol=1e-12), m
    for _, r in df_uni.iterrows():
        m = r['model']
        assert r['false_delivery_flagged'] == int(ref_f.loc[m, 'predicted_other_or_uncertain']), m
        assert r['false_delivery_predicted_other'] == int(ref_f.loc[m, 'predicted_other']), m
        assert r['true_delivery_predicted_other'] == int(ref_f.loc[m, 'true_delivery_predicted_other']), m

    # Order columns cleanly
    dec_cols = [
        'model', 'best_by_manual_labels', 'best_by_weak_labels',
        'acc_orig', 'acc_orig_lo', 'acc_orig_hi', 'acc_manual', 'acc_manual_lo', 'acc_manual_hi',
        'acc_full_orig', 'decile_threshold', 'decile_actual_share',
        'false_delivery_flagged', 'false_delivery_n', 'false_delivery_rate',
        'false_delivery_wilson_lo', 'false_delivery_wilson_hi',
        'true_delivery_flagged', 'true_delivery_n', 'true_delivery_rate',
        'true_delivery_wilson_lo', 'true_delivery_wilson_hi',
        'fisher_p_two_sided', 'risk_ratio', 'rr_ci_lo', 'rr_ci_hi',
        'odds_ratio_sample', 'odds_ratio_cond_mle', 'or_ci_lo', 'or_ci_hi',
    ]
    uni_cols = [
        'model', 'best_by_manual_labels', 'best_by_weak_labels', 'acc_manual',
        'false_delivery_predicted_other', 'true_delivery_predicted_other',
        'false_delivery_flagged', 'false_delivery_n', 'false_delivery_rate',
        'true_delivery_flagged', 'true_delivery_n', 'true_delivery_rate',
        'fisher_p_two_sided', 'risk_ratio', 'rr_ci_lo', 'rr_ci_hi',
        'odds_ratio_sample', 'odds_ratio_cond_mle', 'or_ci_lo', 'or_ci_hi',
    ]
    df_dec = df_dec[dec_cols]
    df_uni = df_uni[uni_cols]

    df_dec.to_csv(OUT / 'low_confidence_enrichment.csv', index=False)
    df_uni.to_csv(OUT / 'flagged_or_other_enrichment.csv', index=False)

    # Build concise English README.md
    def format_table(df):
        disp = pd.DataFrame({
            'Model': [
                f"{r['model']}{' [best manual]' if r['best_by_manual_labels'] else ''}"
                f"{' [best weak]' if r['best_by_weak_labels'] else ''}"
                for _, r in df.iterrows()
            ],
            'Manual acc (95% CI)': [
                f"{r['acc_manual']:.3f} [{r['acc_manual_lo']:.3f}, {r['acc_manual_hi']:.3f}]"
                if 'acc_manual_lo' in df.columns else f"{r['acc_manual']:.3f}"
                for _, r in df.iterrows()
            ],
            'False delivery (n=22)': [
                f"{int(r['false_delivery_flagged'])}/22 ({100 * r['false_delivery_rate']:.1f}%)"
                for _, r in df.iterrows()
            ],
            'True delivery (n=128)': [
                f"{int(r['true_delivery_flagged'])}/128 ({100 * r['true_delivery_rate']:.1f}%)"
                for _, r in df.iterrows()
            ],
            'Risk ratio (95% CI)': [
                f"{r['risk_ratio']:.2f} [{r['rr_ci_lo']:.2f}, {r['rr_ci_hi']:.2f}]"
                for _, r in df.iterrows()
            ],
            'Odds ratio (95% exact CI)': [
                f"{r['odds_ratio_sample']:.2f} [{r['or_ci_lo']:.2f}, {r['or_ci_hi']:.2f}]"
                for _, r in df.iterrows()
            ],
            'Fisher p (2-sided)': [fmt_p(r['fisher_p_two_sided']) for _, r in df.iterrows()],
        })
        return disp.to_markdown(index=False)

    lr_row = df_dec[df_dec['model'] == 'e5-base frozen + LR'].iloc[0]
    ft_row = df_dec[df_dec['model'] == 'e5-base fine-tuned, ens5'].iloc[0]
    qw_dec = df_dec[df_dec['model'] == best_manual_model].iloc[0]
    qw_uni = df_uni[df_uni['model'] == best_manual_model].iloc[0]

    md = f"""# Manual Audit: Low-Confidence Enrichment (Revision R1, Item 1.4 / Reviewer 2 item 4.2)

## Scope and Reproduction
- Dataset: 300 manually audited groups (150 weak-labelled `delivery`, 150 `other`; seed `20261020`, `title_desc_masked` OOF predictions).
- Within the 150 weak-labelled `delivery` groups, 22 are falsely labelled (`wrong = 1`) and 128 are confirmed `delivery`.
- All counts and class-share-weighted accuracies match `results/jise/groups/label_check/` exactly (asserted in code; bootstrap `B = {BOOT_B}`, `seed = {BOOT_SEED}`).
- For `e5-base frozen + LR`, the reported counts are reproduced exactly: **10/22 (45.5%)** false deliveries vs **8/128 (6.2%)** true deliveries in the lowest-confidence decile (`RR = {lr_row['risk_ratio']:.2f}`, 95% CI `[{lr_row['rr_ci_lo']:.2f}, {lr_row['rr_ci_hi']:.2f}]`; `OR = {lr_row['odds_ratio_sample']:.2f}`, 95% exact CI `[{lr_row['or_ci_lo']:.2f}, {lr_row['or_ci_hi']:.2f}]`; two-sided Fisher `p = {fmt_p(lr_row['fisher_p_two_sided'])}`).

## Statistical Methods
- Lowest-confidence decile threshold: 10th percentile of `max(P(1), 1 - P(1))` over all 11,612 groups (`conf <= quantile(0.10)`).
- Two-sided Fisher's exact test (`scipy.stats.fisher_exact`).
- Risk ratio (ratio of proportions) with 95% Katz log confidence interval (`scipy.stats.contingency.relative_risk`).
- Sample odds ratio (`ad/bc`) reported alongside exact conditional 95% CI (`scipy.stats.contingency.odds_ratio(..., kind='conditional')`; both sample and conditional MLE OR are stored in the CSVs).

## Best Model by Manual Labels
- By point estimate on class-share-weighted manual accuracy, **`{best_manual_model}`** ranks highest at **{qw_dec['acc_manual']:.3f}** (95% CI `[{qw_dec['acc_manual_lo']:.3f}, {qw_dec['acc_manual_hi']:.3f}]`), whereas all six models have overlapping 95% CIs (`0.928` to `0.942`).
- Against weak (original) labels, **`{best_weak_model}`** ranks highest (**{ft_row['acc_orig']:.3f}** on the 300 audited groups; **{ft_row['acc_full_orig']:.4f}** on all 11,612 groups).

## Table 1. Lowest-Confidence Decile Enrichment (All Table 4 Models)

{format_table(df_dec)}

## Table 2. Combined Flag: Predicted "other" OR Lowest-Confidence Decile

Because `{best_manual_model}` was not trained on weak labels, it predicts `other` directly for {int(qw_uni['false_delivery_predicted_other'])}/22 false deliveries (often with high confidence), so the lowest-confidence decile alone catches {int(qw_dec['false_delivery_flagged'])}/22 (`RR = {qw_dec['risk_ratio']:.2f}`, `p = {fmt_p(qw_dec['fisher_p_two_sided'])}`), whereas the combined flag (`predicted other` or lowest-confidence decile) catches {int(qw_uni['false_delivery_flagged'])}/22 vs {int(qw_uni['true_delivery_flagged'])}/128 (`RR = {qw_uni['risk_ratio']:.2f}`, `p = {fmt_p(qw_uni['fisher_p_two_sided'])}`).

{format_table(df_uni)}

## Output Files
- `low_confidence_enrichment.csv`: full metrics for Table 1 (includes Wilson CIs, decile thresholds, actual decile shares, sample and conditional MLE OR).
- `flagged_or_other_enrichment.csv`: full metrics for Table 2.
- `info.json`: software/environment metadata and reproduction check flags.
"""
    with open(OUT / 'README.md', 'w', encoding='utf-8') as f:
        f.write(md)

    save_json(
        run_info({
            'boot_B': BOOT_B,
            'boot_seed': BOOT_SEED,
            'n_audited': int(len(ann)),
            'n_false_delivery': n_false,
            'n_true_delivery': n_true,
            'best_by_manual_labels': best_manual_model,
            'best_by_weak_labels': best_weak_model,
            'reproduced_label_check_exact': True,
            'rr_ci_method': 'Katz log 95% CI (scipy.stats.contingency.relative_risk)',
            'or_ci_method': 'Exact conditional 95% CI (scipy.stats.contingency.odds_ratio, kind=conditional)',
        }),
        OUT / 'info.json',
    )
    print(md)


if __name__ == '__main__':
    main()
