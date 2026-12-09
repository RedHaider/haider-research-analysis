# Atrial fibrillation label recognition from ECG summaries

Kanad Ghose · F544

## Research connection

Compare classifiers on public PTB-XL ECG features, with AFIB as the documented label. This tests records and summary features, without the original signal encoding or a clinical validation claim.

Selected reference — [Deep Learning for Morphological Arrhythmia Classification in Encoded ECG Signal](https://doi.org/10.1109/ICMLA52953.2021.00096)

Other papers listed in the tracker

- [Latency-Aware Dynamic Server and Cooling Capacity Provisioner for Data Centers](https://doi.org/10.1145/3472883.3487015)
- [Flow Disruptions and Mitigation in Virtualized Water-Cooled Data Centers](https://doi.org/10.1109/INDIN41052.2019.8972096)

## Dataset and split

[Public data source](https://physionet.org/content/ptb-xl/1.0.3/)

21,799 examples and 782 model inputs. The experiment contained 11,690 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 17418 | 16207 / 1211 |
| validation | 2183 | 2032 / 151 |
| test | 2198 | 2046 / 152 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.81459 | 0.82243 | +0.96% |
| precision | 0.75706 | 0.78107 | +3.17% |
| recall | 0.88158 | 0.86842 | -1.49% |
| accuracy | 0.97225 | 0.97407 | +0.19% |
| auroc | 0.95718 | 0.97201 | +1.55% |
| average_precision | 0.77021 | 0.8292 | +7.66% |
| brier | 0.025431 | 0.025849 | +1.65% |
| parameters | 783 | 3.3312e+05 | |
| training_seconds | 18.895 | 37.438 | |
| cpu_seconds | 18.859 | 36.188 | |
| batch_inference_seconds | 0.023061 | 0.076352 | |
| post_fit_rss_mib | 144.8 | 288.04 | |
| process_peak_mib | 708.29 | 708.29 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[2003, 43], [18, 134]] to [[2009, 37], [20, 132]]. The neural model changes false positives by -6 and false negatives by +2.
Validation-selected thresholds are 0.550 and 0.900.

Train, validation and test F1 for the baseline are 0.877, 0.812 and 0.815. The corresponding neural scores are 0.906, 0.834 and 0.822. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F544` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

ECG predictors are precomputed measurements linked by ECG identifier. The reference feature release is [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/). Clinical generalization and calibration require separate evaluation.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.8571 for the tree and 0.8224 for the neural model.
