"""Evaluate saved near-domain predictions against the revision R1 consensus."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from jise.revision_r1_annotation import FOLDS, LABELS, MODELS, REVISION, original_oof, read_labels

NEAR_DOMAIN = REVISION / "near_domain"


def fold_probabilities(directory, model, seed_count, near_ids):
    folds = []
    for fold in FOLDS:
        seeds = []
        for seed in range(seed_count):
            path = directory / f"{model}_f{fold}_s{seed}.npz"
            with np.load(path, allow_pickle=False) as archive:
                ids, probabilities = archive["near_id"], archive["p1"]
            if ids.dtype.kind not in "iu" or not np.array_equal(np.sort(ids), near_ids):
                raise ValueError(f"{path.name}: near_id must contain the sample ordinals 1 through 240")
            if probabilities.shape != ids.shape or probabilities.dtype.kind != "f":
                raise ValueError(f"{path.name}: expected one floating-point probability per near_id")
            seeds.append(probabilities[np.argsort(ids)])
        folds.append(np.mean(seeds, axis=0))
    return np.array(folds)


def bootstrap(correct, mask, rng):
    values = correct[mask]
    draws = [rng.choice(values, mask.sum()).mean() for _ in range(4000)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return values.mean(), lo, hi


def evaluate(model, predictions, delivery):
    valid = delivery != "excluded"
    truth = delivery[valid] == "yes"
    correct = predictions[:, valid] == truth
    per_item = correct.mean(axis=0)
    rng = np.random.default_rng(0)
    accuracy, accuracy_low, accuracy_high = bootstrap(per_item, np.ones(len(truth), bool), rng)
    recall, recall_low, recall_high = bootstrap(per_item, truth, rng)
    specificity = bootstrap(per_item, ~truth, rng)[0]
    # The source draws again to report the specificity interval.
    _, specificity_low, specificity_high = bootstrap(per_item, ~truth, rng)
    return {
        "model": model,
        "n": int(valid.sum()),
        "accuracy": accuracy,
        "accuracy_ci_low": accuracy_low,
        "accuracy_ci_high": accuracy_high,
        **{f"accuracy_fold_{fold}": value for fold, value in enumerate(correct.mean(axis=1))},
        "recall": recall,
        "recall_ci_low": recall_low,
        "recall_ci_high": recall_high,
        "false_positive_rate": 1 - specificity,
        "specificity_ci_low": specificity_low,
        "specificity_ci_high": specificity_high,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--predictions", type=Path, default=NEAR_DOMAIN / "preds")
    parser.add_argument("--output", type=Path, help="Write summary CSV to this path")
    parser.add_argument("--reference-preds", type=Path, help="Original masked out-of-fold predictions for deferral statistics")
    args = parser.parse_args()
    near = sorted(
        (row for row in read_labels(args.labels) if row["sample"] == "near240"),
        key=lambda row: int(row["near_id"]),
    )
    near_ids = np.array([int(row["near_id"]) for row in near])
    delivery = np.array([row["final_delivery"] for row in near])
    food = np.array([row["final_food"] for row in near])
    negative = delivery == "no"
    print("Delivery consensus", Counter(delivery.tolist()))
    print(f"All-no baseline {negative.sum() / (delivery != 'excluded').sum():.3f}")
    print("Food consensus among non-delivery", Counter(food[negative].tolist()))

    summary = []
    for model, (_, seed_count) in MODELS.items():
        p = fold_probabilities(args.predictions, model, seed_count, near_ids)
        predicted = p >= 0.5
        row = evaluate(model, predicted, delivery)
        summary.append(row)
        print(f"{model} accuracy {row['accuracy']:.3f} "
              f"[{row['accuracy_ci_low']:.3f}, {row['accuracy_ci_high']:.3f}], "
              f"recall {row['recall']:.3f}, false positive rate {row['false_positive_rate']:.3f}")
        print(f"  FPR food {predicted[:, negative & (food == 'yes')].mean():.3f}, "
              f"non-food {predicted[:, negative & (food == 'no')].mean():.3f}")
        if args.reference_preds is not None:
            full = original_oof(args.reference_preds, model)
            threshold = np.quantile(np.maximum(full, 1 - full), 0.1)
            false_positives = predicted & negative
            low = np.maximum(p, 1 - p) <= threshold
            print(f"  Low confidence among false positives {low[false_positives].mean():.3f}, "
                  f"among all predictions {low.mean():.3f}")

    if args.output is not None:
        with args.output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]), lineterminator="\n")
            writer.writeheader()
            for row in summary:
                writer.writerow({
                    key: f"{value:.6f}" if isinstance(value, (float, np.floating)) else value
                    for key, value in row.items()
                })


if __name__ == "__main__":
    main()
