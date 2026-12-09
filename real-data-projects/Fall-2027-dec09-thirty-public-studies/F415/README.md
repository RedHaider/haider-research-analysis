# Predict average lighting demand over one hour

James Clause · F415

## Research connection

Energy-aware decision support motivates a forecast benchmark. Home lighting data cannot quantify software energy savings.

Selected reference — [SEEDS: a software engineer's energy-optimization decision support framework](https://doi.org/10.1145/2568225.2568297)

Other papers listed in the tracker

- [An empirical study of practitioners' perspectives on green software engineering](https://doi.org/10.1145/2884781.2884810)
- [Supporting software evolution through feedback on executing/skipping energy tests for proposed source code changes](https://doi.org/10.1002/smr.2155)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)

Use 24 preceding readings to forecast the mean over the target window. Split chronologically with gaps to avoid shared raw readings across partitions.

The prepared dataset contains 19,706 examples and 24 model inputs. The three partitions use 19,646 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 11990 | Continuous target |
| validation | 3714 | Continuous target |
| test | 3942 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 2.042 | 1.963 | -3.86% |
| rmse | 3.3337 | 3.2435 | -2.71% |
| r2 | 0.47869 | 0.50654 | +5.82% |
| parameters | 25 | 3.2624e+05 | |
| training_seconds | 0.016614 | 34.841 | |
| cpu_seconds | 0 | 32.25 | |
| batch_inference_seconds | 0.0001761 | 0.24936 | |
| post_fit_rss_mib | 270.17 | 352.36 | |
| process_peak_mib | 291.23 | 355.74 | |

Held-out RMSE improved (3.3337 to 3.2435). The neural fit took 2097.1 times the baseline fit time.

Train, validation and test RMSE for the baseline are 4.868, 3.763 and 3.334. The corresponding neural scores are 4.799, 3.719 and 3.243. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F415` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out RMSE was 3.1889 for the tree and 3.2435 for the neural model.
