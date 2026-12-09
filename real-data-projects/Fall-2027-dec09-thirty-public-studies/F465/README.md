# Detect high rental demand using historical weather and calendar data

Amy McGovern · F465

## Research connection

The explanation-methods paper motivates comparing simple and nonlinear models of weather-dependent outcomes. This evaluates prediction quality without comparing attribution algorithms.

Selected reference — [Comparing Explanation Methods for Traditional Machine Learning Models Part 2: Quantifying Model Explainability Faithfulness and Improvements with Dimensionality Reduction](https://doi.org/10.48550/arXiv.2211.10378)

Other papers listed in the tracker

- [Day-Ahead Hail Prediction Integrating Machine Learning with Storm-Scale Numerical Weather Models](https://doi.org/10.1609/aaai.v29i2.19053)
- [Machine Learning Estimation of Maximum Vertical Velocity from Radar](https://doi.org/10.48550/arXiv.2310.09392)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

Use preceding-hour weather and the next hour's known calendar. Drop pairs separated by missing hours. Use a chronological split with 24-example gaps. Counts are rentals per hour.

The prepared dataset contains 17,303 examples and 11 model inputs. The three partitions use 17,255 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 10530 | 8955 / 1575 |
| validation | 3264 | 2020 / 1244 |
| test | 3461 | 2245 / 1216 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.60447 | 0.83356 | +37.90% |
| precision | 0.63333 | 0.91122 | +43.88% |
| recall | 0.57812 | 0.76809 | +32.86% |
| accuracy | 0.73418 | 0.89223 | +21.53% |
| auroc | 0.76826 | 0.96076 | +25.06% |
| average_precision | 0.64157 | 0.93384 | +45.55% |
| brier | 0.19371 | 0.10049 | -48.12% |
| parameters | 12 | 2.0976e+05 | |
| training_seconds | 0.080787 | 21.677 | |
| cpu_seconds | 0.078125 | 19.609 | |
| batch_inference_seconds | 0.00087916 | 0.059241 | |
| post_fit_rss_mib | 267.59 | 340.54 | |
| process_peak_mib | 274.84 | 341.77 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1838, 407], [513, 703]] to [[2154, 91], [282, 934]]. The neural model changes false positives by -316 and false negatives by -231.
Validation-selected thresholds are 0.575 and 0.225.

Held-out F1 improved (0.6045 to 0.8336). The neural fit took 268.3 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.449, 0.641 and 0.604. The corresponding neural scores are 0.681, 0.869 and 0.834. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F465` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.8291 for the tree and 0.8336 for the neural model.
