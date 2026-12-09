# Identify chronic absence risk with school transfer

Ionut Cardei · F590

## Research connection

Student success modeling motivates evaluation across schools. Coursework is removed and this cross-sectional benchmark cannot establish prospective performance.

Selected reference — [Predicting Student Success with Heterogeneous Graph Deep Learning and Machine Learning Models](https://doi.org/10.48550/arXiv.2601.06729)

Other papers listed in the tracker

- [Space-time graph path planner for unsignalized intersection management with a V2V agent coordination architecture](https://doi.org/10.1016/j.tcs.2024.114871)
- [A Mobile Device Prototype Application for the Detection and Prediction of Node Faults in Wireless Sensor Networks](https://arxiv.org/abs/1401.5306)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/320/student+performance)

Train and validate at Gabriel Pereira. Test at Mousinho da Silveira. Drop school, intermediate grades, final grade and absences from the features. The test cohort has 46 students.

The prepared dataset contains 395 examples and 53 model inputs. The three partitions use 395 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 268 | 164 / 104 |
| validation | 81 | 46 / 35 |
| test | 46 | 34 / 12 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.40741 | 0.42105 | +3.35% |
| precision | 0.2619 | 0.26667 | +1.82% |
| recall | 0.91667 | 1 | +9.09% |
| accuracy | 0.30435 | 0.28261 | -7.14% |
| auroc | 0.57598 | 0.5 | -13.19% |
| average_precision | 0.34022 | 0.26324 | -22.63% |
| brier | 0.35489 | 0.37544 | +5.79% |
| parameters | 54 | 2.1648e+05 | |
| training_seconds | 0.02054 | 3.2895 | |
| cpu_seconds | 0.03125 | 2.2969 | |
| batch_inference_seconds | 0.00013306 | 0.0018631 | |
| post_fit_rss_mib | 264.95 | 340.41 | |
| process_peak_mib | 264.95 | 340.41 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[3, 31], [1, 11]] to [[1, 33], [0, 12]]. The neural model changes false positives by +2 and false negatives by -1.
Validation-selected thresholds are 0.175 and 0.050.

Held-out F1 improved (0.4074 to 0.4211). The neural fit took 160.2 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.601, 0.635 and 0.407. The corresponding neural scores are 0.571, 0.609 and 0.421. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F590` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.4138 for the tree and 0.4211 for the neural model.
