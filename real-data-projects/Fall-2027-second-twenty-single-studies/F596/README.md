# Purchase prediction on a hidden seasonal cohort

Paul Rosen · F596

## Research connection

Test whether models retain predictive performance under a calendar holdout with selected input values missing. This is a data-wrangling stress test and does not evaluate a visual editing interface.

Selected reference — [Towards Scalable Visual Data Wrangling via Direct Manipulation](https://vldb.org/cidrdb/2026/towards-scalable-visual-data-wrangling-via-direct-manipulation.html)

Other papers listed in the tracker

- [TopoX: A Suite of Python Packages for Machine Learning on Topological Domains](https://doi.org/10.48550/arXiv.2402.02441)
- [Visual Detection of Structural Changes in Time-Varying Graphs Using Persistent Homology](https://doi.org/10.1109/PacificVis.2018.00024)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)

12,205 examples and 64 model inputs. The experiment contained 11,838 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 6520 | 5789 / 731 |
| validation | 997 | 796 / 201 |
| test | 4688 | 3712 / 976 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.40979 | 0.37221 | -9.17% |
| precision | 0.26754 | 0.28937 | +8.16% |
| recall | 0.875 | 0.52152 | -40.40% |
| accuracy | 0.47526 | 0.63375 | +33.35% |
| auroc | 0.69115 | 0.65518 | -5.20% |
| average_precision | 0.34359 | 0.29458 | -14.26% |
| brier | 0.24382 | 0.29338 | +20.33% |
| parameters | 65 | 2.1824e+05 | |
| training_seconds | 0.093275 | 9.8748 | |
| cpu_seconds | 0.09375 | 8.9688 | |
| batch_inference_seconds | 0.0022093 | 0.10955 | |
| post_fit_rss_mib | 268.47 | 340.18 | |
| process_peak_mib | 287.93 | 340.19 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1374, 2338], [122, 854]] to [[2462, 1250], [467, 509]]. The neural model changes false positives by -1088 and false negatives by +345.
Validation-selected thresholds are 0.400 and 0.700.

Train, validation and test F1 for the baseline are 0.295, 0.362 and 0.410. The corresponding neural scores are 0.381, 0.357 and 0.372. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F596` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.3820 for the tree and 0.3722 for the neural model.
