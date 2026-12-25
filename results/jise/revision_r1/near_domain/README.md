# R1 near-domain evaluation

The 240 communities in this sample were selected for topical proximity to food
delivery. The saved predictions cover six models and five training folds.
Each `preds/*.npz` contains the sample ordinals `near_id` (1 through 240) and
delivery probabilities `p1`. The Qwen files also carry the numeric `hard`
response. The companion JSON files contain model, fold and run diagnostics.

The evaluation joins predictions to the annotation table by `near_id`. It
averages seed probabilities within each fold before applying the 0.5 threshold.
Accuracy and the false-positive rate describe the five fold models on the 219
communities with a binary delivery consensus. Bootstrap intervals resample
communities. `summary.csv` includes the fold accuracies, overall accuracy,
recall, the false-positive rate, and the specificity interval.

From the repository root, with NumPy installed, run:

```sh
PYTHONPATH=src python3 -m jise.revision_r1_near_domain_eval \
  --output results/jise/revision_r1/near_domain/summary.csv
```

Use `--labels` or `--predictions` to select alternate input paths.
`--reference-preds` additionally reports confidence-based deferral using the
original masked out-of-fold predictions.

Qualified holders of the original data can rerun prediction generation using
`PYTHONPATH=src python3 -m jise.revision_r1_near_domain_predict --help`.
Generation requires a private CSV with the columns `near_id`, `title`, and
`description`, the original training dataset and masked reference predictions,
and the corresponding model runtime. The stages are `tfidf`, `e5lr`, `cnn`,
`ft`, and `llm`. The generator skips existing prediction files, so use a
separate checkout or move the saved predictions aside locally to rerun inference.

The `near240` model input, community names and text, platform identifiers, and
profile links are withheld to prevent re-identification. The R1 keys and
annotation workbooks are also kept private. The saved predictions and the
anonymized `near240` rows in `labels.csv` suffice to reproduce the reported
evaluation.
