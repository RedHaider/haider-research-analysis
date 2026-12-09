# Customer outcome prediction after field corruption

El Kindi Rezig · F597

## Research connection

Apply deterministic missingness to several non-target fields, impute from training only, and evaluate by visitor cohort. This exercises a missing-data pipeline without claiming to reproduce Horizon’s dependency discovery.

Selected reference — [Horizon: Scalable Dependency-driven Data Cleaning](https://www.vldb.org/pvldb/vol14/p2546-rezig.pdf)

Other papers listed in the tracker

- [Leveraging Structured and Unstructured Data for Tabular Data Cleaning](https://doi.org/10.1109/BigData62323.2024.10825257)
- [Data Cleaning in the Era of Data Science: Challenges and Opportunities](https://vldb.org/cidrdb/2021/data-cleaning-in-the-era-of-data-science-challenges-and-opportunities.html)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)

12,205 examples and 56 model inputs. The experiment contained 11,756 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 1383 | 1042 / 341 |
| validation | 391 | 294 / 97 |
| test | 10431 | 8961 / 1470 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.31587 | 0.28847 | -8.68% |
| precision | 0.22332 | 0.20848 | -6.64% |
| recall | 0.53946 | 0.46803 | -13.24% |
| accuracy | 0.67069 | 0.67462 | +0.59% |
| auroc | 0.67426 | 0.64465 | -4.39% |
| average_precision | 0.24231 | 0.19943 | -17.70% |
| brier | 0.21626 | 0.26108 | +20.72% |
| parameters | 57 | 2.1696e+05 | |
| training_seconds | 0.030337 | 5.7629 | |
| cpu_seconds | 0.03125 | 4.5625 | |
| batch_inference_seconds | 0.0042091 | 0.21375 | |
| post_fit_rss_mib | 268.8 | 338.86 | |
| process_peak_mib | 276.26 | 339.4 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[6203, 2758], [677, 793]] to [[6349, 2612], [782, 688]]. The neural model changes false positives by -146 and false negatives by +105.
Validation-selected thresholds are 0.500 and 0.650.

Train, validation and test F1 for the baseline are 0.497, 0.473 and 0.316. The corresponding neural scores are 0.655, 0.488 and 0.288. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F597` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.3058 for the tree and 0.2885 for the neural model.
