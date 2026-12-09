# Inertial recognition under block feature loss

Steve Goddard · F609

## Research connection

Use the public subject holdout and batch timing to compare a simple model and a deep model. Timing addresses a small software inference cost, without testing embedded deadlines or a particular device.

Selected reference — [Design and optimization for embedded and real-time computing systems and applications](https://doi.org/10.1016/j.sysarc.2014.01.001)

Other papers listed in the tracker

- [WARP: On-the-fly Program Synthesis for Agile, Real-time, and Reliable Wireless Networks](https://doi.org/10.1145/3412382.3458270)
- [Stochastic performance trade-offs in the design of real-time wireless sensor networks](https://doi.org/10.1109/ICCNC.2015.7069471)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

10,299 examples and 561 model inputs. The experiment contained 1,069,700 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5506 | 4561 / 945 |
| validation | 1846 | 1505 / 341 |
| test | 2947 | 2456 / 491 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.84683 | 0.86922 | +2.64% |
| precision | 0.81273 | 0.8403 | +3.39% |
| recall | 0.88391 | 0.9002 | +1.84% |
| accuracy | 0.94673 | 0.95487 | +0.86% |
| auroc | 0.97783 | 0.9839 | +0.62% |
| average_precision | 0.92523 | 0.94323 | +1.95% |
| brier | 0.037925 | 0.037983 | +0.15% |
| parameters | 562 | 2.9776e+05 | |
| training_seconds | 2.4492 | 15.506 | |
| cpu_seconds | 2.4531 | 14.125 | |
| batch_inference_seconds | 0.015376 | 0.09202 | |
| post_fit_rss_mib | 282.13 | 358.46 | |
| process_peak_mib | 401.7 | 401.7 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[2356, 100], [57, 434]] to [[2372, 84], [49, 442]]. The neural model changes false positives by -16 and false negatives by -8.
Validation-selected thresholds are 0.400 and 0.400.

Train, validation and test F1 for the baseline are 0.903, 0.874 and 0.847. The corresponding neural scores are 0.922, 0.876 and 0.869. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F609` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.8704 for the tree and 0.8692 for the neural model.
