# R1 manual annotation

`labels.csv` combines the 300-community weak-label audit (`audit300`) and the
anonymized 240-community near-domain sample (`near240`).
`audit300` is the same sample as in
[`annotation/manual_label_check.xlsx`](../../../../annotation/manual_label_check.xlsx),
which already publishes the communities' `vk_id`, titles, and descriptions.
The [Manual label check section](../../../../README.md#manual-label-check)
describes that sample. The original weak label is recorded for `audit300` as
`delivery` or `other`.

`row_id` follows the first annotator's row order across both samples, with
`audit300` and `near240` interleaved. The `audit300` rows appear in a different
order from column `n` in the published workbook. For `near240`, `near_id` is
the sample ordinal used in the prediction archives.

The `a1_*`, `a2_*` and `a3_*` columns record the three annotators’ responses
to the delivery and food questions. A response is `yes`, `no`, `unclear`, or
blank when absent. A final class requires at least two matching binary responses.
`excluded` means that the question had no binary majority. Kappa compares A1
with A2, first on pairs of binary responses and then with `unclear` as a third
category. Blank responses are excluded in both cases.

From the repository root, with NumPy installed, run:

```sh
PYTHONPATH=src python3 -m jise.revision_r1_annotation
```

Use `--labels` to select an alternative copy of the label table. The report
includes agreement with bootstrap intervals, consensus counts, and weak-label
error counts with Wilson intervals.

The optional original-model audit also requires SciPy, the original masked
out-of-fold predictions, and a locally prepared CSV. Supply their paths with
`--reference-preds` and `--audit-reference`. The latter uses `row_id`,
`audit_order` (the row order of the original audit prediction table),
`oof_row` (the zero-based row index in the original predictions),
`legacy_delivery` (yes, no, or blank), `legacy_response` (the original reviewer’s
categorical response), and one saved probability column for each model stem in the
near-domain `summary.csv`. Prepare this table locally from the audit reference
records using the internal correspondence.

Community names, text, platform identifiers, and profile links for `near240`
are withheld to prevent re-identification. The R1 annotation workbooks,
correspondence keys, annotator comments and questionnaires, and local audit
reference table are also kept private.
