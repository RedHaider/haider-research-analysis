# Forest cover classification across wilderness areas

Dhireesha Kudithipudi · F494

## Research connection

The classification-engine paper motivates a cross-region generalization check. Predict cover type 2 using public cartographic measurements, with wilderness areas separated across splits.

Selected reference — [Extreme learning machine as a generalizable classification engine](https://doi.org/10.1109/IJCNN.2017.7966279)

Other papers listed in the tracker

- [NEO: Neuron State Dependent Mechanisms for Efficient Continual Learning](https://doi.org/10.1145/3584954.3584960)
- [A current-mode CMOS/memristor hybrid implementation of an extreme learning machine](https://doi.org/10.1145/2591513.2591572)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/31/covertype)

581,012 examples and 50 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 9500 | 4383 / 5117 |
| validation | 2700 | 1375 / 1325 |
| test | 3200 | 2923 / 277 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.15933 | 0.15933 | +0.00% |
| precision | 0.086563 | 0.086563 | +0.00% |
| recall | 1 | 1 | +0.00% |
| accuracy | 0.086563 | 0.086563 | +0.00% |
| auroc | 0.14669 | 0.44873 | +205.91% |
| average_precision | 0.048612 | 0.078797 | +62.10% |
| brier | 0.87613 | 0.84226 | -3.87% |
| parameters | 51 | 2.16e+05 | |
| training_seconds | 0.33333 | 13.707 | |
| cpu_seconds | 0.32812 | 12.203 | |
| batch_inference_seconds | 0.0045133 | 0.067914 | |
| post_fit_rss_mib | 385.27 | 456.79 | |
| process_peak_mib | 763.71 | 763.71 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[0, 2923], [0, 277]] to [[0, 2923], [0, 277]]. The neural model changes false positives by +0 and false negatives by +0.
Validation-selected thresholds are 0.425 and 0.150.

Train, validation and test F1 for the baseline are 0.795, 0.636 and 0.159. The corresponding neural scores are 0.790, 0.620 and 0.159. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F494` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.1593 for the tree and 0.1593 for the neural model.
