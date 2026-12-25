"""Reproduce R1 annotation statistics for audit300 and anonymized near240."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np


REVISION = Path(__file__).resolve().parents[2] / "results/jise/revision_r1"
LABELS = REVISION / "annotation/labels.csv"
QUESTIONS = ("delivery", "food")
BINARY = ("yes", "no")
THREE_WAY = (*BINARY, "unclear")
FOLDS = range(5)
# Near-domain model name, original prediction directory, number of seeds.
MODELS = {
    "ft_e5base": ("transformers", 5),
    "e5base_lr": ("classic", 1),
    "cnn": ("keras", 5),
    "tfidf_lr": ("classic", 1),
    "qwen3-8b_4shot": ("llm", 1),
    "qwen2.5-7b-instruct_4shot": ("llm", 1),
}
AUDIT_WEIGHT = {1: 0.9741646572511196 / 2, 0: 1.0258353427488804 / 2}


def votes(row, question):
    return tuple(row[f"a{i}_{question}"] for i in (1, 2, 3))


def majority(row, question):
    counts = Counter(vote for vote in votes(row, question) if vote in BINARY)
    return next((vote for vote, count in counts.items() if count >= 2), "excluded")


def read_labels(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["row_id"]))
    if Counter(row["sample"] for row in rows) != {"audit300": 300, "near240": 240}:
        raise ValueError("Expected 300 audit300 rows and 240 near240 rows")
    if [int(row["row_id"]) for row in rows] != list(range(1, 541)):
        raise ValueError("Expected consecutive row_id values from 1 through 540")
    if sorted(int(row["near_id"]) for row in rows if row["sample"] == "near240") != list(range(1, 241)):
        raise ValueError("Expected consecutive near_id values from 1 through 240")
    for row in rows:
        if row["sample"] == "audit300":
            valid_sample_fields = not row["near_id"] and row["weak_label"] in ("delivery", "other")
        else:
            valid_sample_fields = not row["weak_label"]
        if not valid_sample_fields:
            raise ValueError(f"Invalid sample fields in row {row['row_id']}")
        for question in QUESTIONS:
            if set(votes(row, question)).difference((*THREE_WAY, "")):
                raise ValueError(f"Invalid {question} response in row {row['row_id']}")
            if row[f"final_{question}"] != majority(row, question):
                raise ValueError(f"Invalid final {question} class in row {row['row_id']}")
    return rows


def kappa(a, b, categories):
    observed = (a == b).mean()
    expected = sum((a == category).mean() * (b == category).mean() for category in categories)
    return np.divide(observed - expected, 1 - expected) if expected != 1 else np.nan


def agreement(rows, question, categories, rng):
    pairs = [votes(row, question)[:2] for row in rows]
    a, b = np.array([(a, b) for a, b in pairs if a in categories and b in categories]).T
    n = len(a)
    boot = []
    for _ in range(5000):
        indices = rng.integers(0, n, n)
        boot.append(kappa(a[indices], b[indices], categories))
    return n, round(float((a == b).mean()), 4), round(float(kappa(a, b, categories)), 3), np.round(
        np.nanpercentile(boot, [2.5, 97.5]), 3
    ).tolist()


def wilson(errors, n, z=1.959964):
    p = errors / n
    denominator = 1 + z * z / n
    center = (p + z * z / 2 / n) / denominator
    half_width = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / denominator
    return round(p, 4), round(float(center - half_width), 4), round(float(center + half_width), 4)


def referred(row):
    return any(row[f"a3_{question}"] for question in QUESTIONS)


def annotation_report(rows):
    audit = [row for row in rows if row["sample"] == "audit300"]
    near = [row for row in rows if row["sample"] == "near240"]
    delivery = [row for row in audit if row["weak_label"] == "delivery"]
    other = [row for row in audit if row["weak_label"] == "other"]
    subsets = {"audit300": audit, "near240": near, "audit_delivery": delivery,
               "audit_other": other, "all540": rows}
    rng = np.random.default_rng(20261222)
    print("Agreement fields: n, observed agreement, kappa, bootstrap 95% CI")
    for question in QUESTIONS:
        for name, subset in subsets.items():
            final = Counter(row[f"final_{question}"] for row in subset)
            kappa2 = agreement(subset, question, BINARY, rng)
            kappa3 = agreement(subset, question, THREE_WAY, rng)
            to_third = 0
            for row in subset:
                a1, a2, _ = votes(row, question)
                to_third += referred(row) and not (a1 == a2 and a1 in BINARY)
            print(question, name, "final", dict(final), "kappa2", kappa2, "kappa3", kappa3,
                  "referred on this question", to_third)
    print("A3 delivery response patterns", Counter(votes(row, "delivery") for row in rows if referred(row)))
    for weak, subset, wrong in (("delivery", delivery, "no"), ("other", other, "yes")):
        errors = sum(row["final_delivery"] == wrong for row in subset)
        valid = sum(row["final_delivery"] in BINARY for row in subset)
        print(f"Weak {weak} errors {errors}/{valid}, rate and Wilson 95% CI", wilson(errors, valid))
        for annotator in ("a1", "a2"):
            print(annotator, weak, Counter(row[f"{annotator}_delivery"] for row in subset))
    third_agreement = Counter()
    for row in rows:
        a1, a2, a3 = votes(row, "delivery")
        if referred(row) and a1 == a2 and a1 in BINARY:
            third_agreement[a1, a3] += 1
    print("A3 versus agreed binary A1/A2 delivery responses", third_agreement)
    print("Delivery yes without food yes", sum(
        row["final_delivery"] == "yes" and row["final_food"] != "yes" for row in rows
    ))
    print("Weak-label counts", Counter(row["weak_label"] for row in audit))


def original_oof(root, model):
    family, seed_count = MODELS[model]
    probabilities = np.full(11612, np.nan)
    for fold in FOLDS:
        if family == "llm":
            with np.load(root / family / f"{model}_f{fold}.npz", allow_pickle=False) as archive:
                probabilities[archive["te_idx"]] = archive["p1"]
        else:
            seeds = []
            for seed in range(seed_count):
                with np.load(root / family / f"{model}_f{fold}_s{seed}.npz", allow_pickle=False) as archive:
                    indices = archive["te_idx"]
                    seeds.append(archive["p_te"][:, 1])
                    if seed == 0:
                        test_indices = indices
                    elif not np.array_equal(indices, test_indices):
                        raise ValueError(f"Inconsistent test indices for {model}, fold {fold}")
            probabilities[test_indices] = np.mean(seeds, axis=0)
    if not np.isfinite(probabilities).all():
        raise ValueError(f"Incomplete original out-of-fold predictions for {model}")
    return probabilities


def weighted_accuracy(correct, strata):
    return sum(AUDIT_WEIGHT[s] * correct[strata == s].mean() for s in (0, 1))


def weighted_bootstrap(correct, strata):
    rng = np.random.default_rng(0)
    draws = [
        sum(AUDIT_WEIGHT[s] * rng.choice(correct[strata == s], (strata == s).sum()).mean()
            for s in (0, 1))
        for _ in range(4000)
    ]
    return np.percentile(draws, [2.5, 97.5])


def relative_risk(x1, n1, x0, n0):
    ratio = (x1 / n1) / (x0 / n0)
    se = np.sqrt(1 / x1 - 1 / n1 + 1 / x0 - 1 / n0)
    return ratio, ratio * np.exp(-1.96 * se), ratio * np.exp(1.96 * se)


def audit_model_report(rows, reference, prediction_dir):
    from scipy.stats import fisher_exact

    with reference.open(encoding="utf-8", newline="") as stream:
        audit_ref = {int(row["row_id"]): row for row in csv.DictReader(stream)}
    audit = [row for row in rows if row["sample"] == "audit300"]
    if set(audit_ref) != {int(row["row_id"]) for row in audit}:
        raise ValueError("Audit reference must cover the audit300 row_id values")
    refs = [audit_ref[int(row["row_id"])] for row in audit]
    # The original bootstrap samples from the audit in its out-of-fold table order.
    order = np.argsort([int(row["audit_order"]) for row in refs])
    audit = [audit[i] for i in order]
    refs = [refs[i] for i in order]
    strata = np.array([int(row["weak_label"] == "delivery") for row in audit])
    oof_rows = np.array([int(row["oof_row"]) for row in refs])
    if len(set(oof_rows)) != len(audit) or not np.all((0 <= oof_rows) & (oof_rows < 11612)):
        raise ValueError("Invalid audit out-of-fold row indices")
    encode = {"yes": 1, "no": 0}
    majority_truth = np.array([encode.get(row["final_delivery"], np.nan) for row in audit])
    legacy = np.array([encode.get(row["legacy_delivery"], np.nan) for row in refs])
    first_two = (votes(row, "delivery")[:2] for row in audit)
    agreement_truth = np.array([encode.get(a1, np.nan) if a1 == a2 else np.nan for a1, a2 in first_two])
    print("Legacy response versus consensus", Counter(
        (row["weak_label"], ref["legacy_response"], row["final_delivery"])
        for row, ref in zip(audit, refs)
    ))
    original = {model: original_oof(prediction_dir, model) for model in MODELS}
    audit_probabilities = {model: np.array([float(row[model]) for row in refs]) for model in MODELS}
    for model, full in original.items():
        if not np.allclose(full[oof_rows], audit_probabilities[model], atol=1e-5):
            raise ValueError(f"Audit reference probabilities differ for {model}")
    variants = {
        "majority": majority_truth,
        "legacy": legacy,
        "legacy on majority subset": np.where(np.isfinite(majority_truth), legacy, np.nan),
        "A1/A2 binary agreement": agreement_truth,
    }
    for name, truth in variants.items():
        keep = np.isfinite(truth)
        y = truth[keep]
        st = strata[keep]
        bad = (st == 1) & (y == 0)
        good = (st == 1) & (y == 1)
        print(name, "n", keep.sum(), "weak delivery", (st == 1).sum(), "wrong", bad.sum())
        for model, full in original.items():
            prediction = (audit_probabilities[model][keep] >= 0.5).astype(int)
            confidence = np.maximum(full, 1 - full)
            low = confidence[oof_rows[keep]] <= np.quantile(confidence, 0.1)
            x1, x0 = low[bad].sum(), low[good].sum()
            risk, risk_low, risk_high = relative_risk(x1, bad.sum(), x0, good.sum())
            p = fisher_exact([[x1, bad.sum() - x1], [x0, good.sum() - x0]])[1]
            correct = (prediction == y).astype(float)
            lo, hi = weighted_bootstrap(correct, st)
            weak_acc = weighted_accuracy((prediction == st).astype(float), st)
            manual_acc = weighted_accuracy(correct, st)
            print(f"{model}: weak {weak_acc:.3f}, manual {manual_acc:.3f} [{lo:.3f}, {hi:.3f}], "
                  f"low10 bad {x1}/{bad.sum()} good {x0}/{good.sum()}, "
                  f"RR {risk:.1f} ({risk_low:.1f}-{risk_high:.1f}), p={p:.2g}, "
                  f"bad predicted other {(prediction[bad] == 0).sum()}, "
                  f"either {((prediction == 0) | low)[bad].sum()}, "
                  f"good predicted other {(prediction[good] == 0).sum()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--audit-reference", type=Path, help="Local audit reference table, keyed by row_id")
    parser.add_argument("--reference-preds", type=Path, help="Original masked out-of-fold prediction directory")
    args = parser.parse_args()
    if (args.audit_reference is None) != (args.reference_preds is None):
        parser.error("--audit-reference and --reference-preds must be supplied together")
    rows = read_labels(args.labels)
    annotation_report(rows)
    if args.audit_reference is not None:
        audit_model_report(rows, args.audit_reference, args.reference_preds)


if __name__ == "__main__":
    main()
