# Activity identification with reduced inertial feature availability

Yincheng Jin · F548

## Research connection

Use handheld-phone inertial data with a subject-separated split and missing measurements. Inertial recognition is the shared idea. This study does not translate sign language or use ring sensors.

Selected reference — [SignRing: Continuous American Sign Language Recognition Using IMU Rings and Virtual IMU Data](https://doi.org/10.1145/3610881)

Other papers listed in the tracker

- [Toward Scalable ASL Education: Egocentric Stereo Sensing with LLM Feedback for Error-Aware Learning](https://doi.org/10.1145/3772318.3790774)
- [Handleap: towards contact-free gesture interaction with earphones via acoustic sensing](https://doi.org/10.1007/s42486-024-00180-x)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

10,299 examples and 561 model inputs. The experiment contained 463,150 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5613 | 4877 / 736 |
| validation | 1739 | 1489 / 250 |
| test | 2947 | 2527 / 420 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.92231 | 0.92346 | +0.12% |
| precision | 0.97354 | 0.95897 | -1.50% |
| recall | 0.87619 | 0.89048 | +1.63% |
| accuracy | 0.97896 | 0.97896 | +0.00% |
| auroc | 0.99737 | 0.9934 | -0.40% |
| average_precision | 0.98652 | 0.97734 | -0.93% |
| brier | 0.013389 | 0.018442 | +37.74% |
| parameters | 562 | 2.9776e+05 | |
| training_seconds | 1.0545 | 20.396 | |
| cpu_seconds | 1.0469 | 14.391 | |
| batch_inference_seconds | 0.017092 | 0.066434 | |
| post_fit_rss_mib | 280.45 | 359.88 | |
| process_peak_mib | 401.29 | 401.29 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[2517, 10], [52, 368]] to [[2511, 16], [46, 374]]. The neural model changes false positives by +6 and false negatives by -6.
Validation-selected thresholds are 0.725 and 0.575.

Train, validation and test F1 for the baseline are 1.000, 0.963 and 0.922. The corresponding neural scores are 1.000, 0.970 and 0.923. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F548` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.8883 for the tree and 0.9235 for the neural model.
