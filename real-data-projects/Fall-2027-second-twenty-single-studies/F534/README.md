# Two-hour mean appliance power forecast

Xingquan Zhu · F534

## Research connection

Test short-horizon electricity demand prediction with chronological windows and a no-overlap gap. This is household appliance demand, with no grid-scale inference.

Selected reference — [Statistical and Machine Learning Approaches for Electrical Energy Forecasting](https://doi.org/10.1002/widm.70033)

Other papers listed in the tracker

- [Machine Learning for Android Malware Detection Using Permission and API Calls](https://doi.org/10.1109/ICTAI.2013.53)
- [Multi-Label Graph Convolutional Network Representation Learning](https://doi.org/10.1109/TBDATA.2020.3019478)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)

19,700 examples and 24 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 12178 | Continuous target |
| validation | 3510 | Continuous target |
| test | 3940 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 32.947 | 30.527 | -7.34% |
| rmse | 49.771 | 47.155 | -5.26% |
| r2 | 0.38918 | 0.45169 | +16.06% |
| parameters | 25 | 3.2624e+05 | |
| training_seconds | 0.047784 | 50.496 | |
| cpu_seconds | 0.03125 | 37.609 | |
| batch_inference_seconds | 0.00069006 | 0.24023 | |
| post_fit_rss_mib | 266.71 | 351.97 | |
| process_peak_mib | 287.76 | 352.02 | |

Train, validation and test RMSE for the baseline are 58.471, 53.046 and 49.771. The corresponding neural scores are 48.750, 49.665 and 47.155. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F534` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out RMSE was 46.6112 for the tree and 47.1552 for the neural model.
