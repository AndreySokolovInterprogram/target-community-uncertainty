# Inter-Rater Agreement for the Manual Audit (Revision R1, Item 1.7 / Reviewer 2 Item 2.2)

## Status
- **Awaiting second-annotator spreadsheet.** No real inter-rater agreement numbers exist yet.
- The analysis script [`src/jise/revision_r1_kappa.py`](../../../../src/jise/revision_r1_kappa.py) is implemented and verified on a deterministic synthetic test (`--self-test`) that writes only to a temporary directory and never places synthetic results in this folder.

## Input Specification
1. **Annotator 1** (`annotation/manual_label_check.xlsx`, sheet `annotation`, 300 communities = 150 weak-labeled `delivery` + 150 weak-labeled `other`):
   - Derived binary class = original `label` if `label_correct == 'yes'`, and the opposite class (`delivery` <-> `other`) if `label_correct == 'no'`.
   - Numeric VK community ID is parsed from `link` and cross-checked against `vk_id`.
2. **Annotator 2** (`.xlsx`, first sheet by default or `--rater2-sheet`):
   - Expected columns: `№`, `ссылка`, `название`, `описание`, `это доставка готовой еды? (да / нет / непонятно)`, `комментарий`.
   - Matched 1-to-1 with Annotator 1 by numeric VK community ID extracted from `ссылка` (`vk.com/club<id>`, `public<id>`, `event<id>`, `id<id>`).
   - Answer mapping (case- and whitespace-normalized): `да` -> `delivery`, `нет` -> `other`, `непонятно` -> excluded from Cohen's kappa and 2×2 tables, counted separately.

## Metrics Computed
Computed both for **all matched communities** (`all_matched`) and separately for the **150 communities with original weak label `delivery`** (`orig_label_delivery_150`):
- Cohen's $\kappa$ with 95% percentile bootstrap confidence interval (`n_boot = 10,000`, `seed = 20261020`), cross-checked against `sklearn.metrics.cohen_kappa_score`.
- Percent agreement ($p_o$) with 95% percentile bootstrap CI.
- 2×2 contingency table (`rater1` rows × `rater2` columns: `delivery`, `other`).
- Count of `unclear` (`непонятно`) items excluded from $\kappa$.
- List of disagreements and unclear items (written strictly to the private output directory).

## Privacy-Preserving Output Split
Because this repository is public and community texts/URLs/comments must not be committed:
- **Public directory** (`--out-dir`, default `results/jise/revision_r1/kappa/`): receives **aggregate statistics only** (`kappa_summary.csv`, `confusion_2x2.csv`, `info.json`, `README.md`) with zero community titles, descriptions, comments, links, or VK IDs.
- **Private directory** (`--private-dir`, default `_context/kappa_private/`, excluded from git via `.git/info/exclude`): receives `disagreements.csv` and `unclear.csv` containing full community metadata and annotator comments for author review.
- The script enforces a guard that refuses to write private files inside `results/`.

## Commands
Run once the second annotator's `.xlsx` file is available:
```bash
PYTHONPATH=src .venv/bin/python -m jise.revision_r1_kappa --rater2 path/to/rater2.xlsx
```
Run synthetic self-test (temporary directory only; writes nothing to `results/` or `_context/`):
```bash
PYTHONPATH=src .venv/bin/python -m jise.revision_r1_kappa --self-test
```
