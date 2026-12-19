# CNN, LSTM and GRU tuning

This is a sensitivity check of the recurrent and convolutional baselines on `title_desc_masked`. The submitted settings came from the original group-classification notebook and were not tuned.

For each outer fold, configurations were compared on the fixed inner validation split (10% of the training part) with model seed 0. The test fold was not used for selection. The selected configuration was then trained with seeds 0 to 4 and evaluated on the outer test fold.

| Setting | Values |
|---|---|
| CNN filters | 64, 128 (kernel size 8, dense layer 128) |
| LSTM and GRU units | 16, 64, 128 |
| Dropout | 0, 0.3 |
| Epochs | up to 20, early stopping on validation accuracy with patience 2 |
| Other settings | embedding size 32, batch size 128, Adam |

Results are means ± sample standard deviations over five folds, with the five seeds averaged within each fold.

| Model | Accuracy, submitted | Accuracy, tuned | Macro-F1, submitted | Macro-F1, tuned |
|---|---:|---:|---:|---:|
| CNN | 0.9619 ± 0.0039 | 0.9593 ± 0.0029 | 0.9619 ± 0.0039 | 0.9592 ± 0.0030 |
| LSTM | 0.9585 ± 0.0040 | 0.9607 ± 0.0038 | 0.9584 ± 0.0040 | 0.9606 ± 0.0038 |
| GRU | 0.9535 ± 0.0046 | 0.9596 ± 0.0038 | 0.9534 ± 0.0046 | 0.9595 ± 0.0038 |

The submitted CNN had 350 filters, whereas the grid covered only 64 and 128. Its slightly lower accuracy after selection therefore does not show that tuning is harmful. LSTM and GRU improved slightly. All three remain below TF-IDF + LR (0.9626), frozen e5-base + LR (0.9684) and the fine-tuned e5-base model (0.9751).

Fit times in `summary.csv` are not comparable across models, because two processes ran at the same time on one laptop.

```bash
PYTHONPATH=src python -m jise.revision_r1_rnn_tuning
```
