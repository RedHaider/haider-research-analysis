# Predict low-temperature events on an ordered holdout

Jessica Lin · F486

## Research connection

RandomAD motivates testing unusual sequential behavior. The event is a negative deviation from the mean of the previous six readings, with an early-training tenth-percentile cutoff and ordered holdouts. This is a supervised forecast proxy.

Selected reference — [RandomAD: A Random Kernel-Based Anomaly Detector for Time Series](https://doi.org/10.1007/978-3-032-05962-8_10)

Other papers listed in the tracker

- [Developer Productivity for Humans, Part 7: Software Quality](https://doi.org/10.1109/MS.2023.3324830)
- [Interactive Dialogue Agents via Reinforcement Learning on Hindsight Regenerations](https://doi.org/10.48550/arXiv.2411.05194)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)

19,711 examples and 24 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 11998 | 10798 / 1200 |
| validation | 3720 | 3055 / 665 |
| test | 3943 | 3154 / 789 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.94402 | 0.91828 | -2.73% |
| precision | 0.94764 | 0.90418 | -4.59% |
| recall | 0.94043 | 0.93283 | -0.81% |
| accuracy | 0.97768 | 0.96678 | -1.12% |
| auroc | 0.99573 | 0.99408 | -0.17% |
| average_precision | 0.98467 | 0.97842 | -0.63% |
| brier | 0.039508 | 0.062487 | +58.16% |
| parameters | 25 | 3.2624e+05 | |
| training_seconds | 0.34779 | 42.704 | |
| cpu_seconds | 0.35938 | 34.969 | |
| batch_inference_seconds | 0.00049026 | 0.25848 | |
| post_fit_rss_mib | 270.12 | 352.81 | |
| process_peak_mib | 291.24 | 356.2 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[3113, 41], [47, 742]] to [[3076, 78], [53, 736]]. The neural model changes false positives by +37 and false negatives by +6.
Validation-selected thresholds are 0.800 and 0.850.

Train, validation and test F1 for the baseline are 0.920, 0.922 and 0.944. The corresponding neural scores are 0.874, 0.905 and 0.918. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F486` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.5416 for the tree and 0.9183 for the neural model.
