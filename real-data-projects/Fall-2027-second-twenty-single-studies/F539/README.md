# Short-horizon dew-point forecast

Giri Narasimhan · F539

## Research connection

Benchmark next-window dew-point forecasting with ordered holdouts. This applies the paper’s time-series comparison question to observed environmental data.

Selected reference — [Time Series Forecasting (TSF) Using Various Deep Learning Models](https://doi.org/10.48550/arXiv.2204.11115)

Other papers listed in the tracker

- [FIDLAR: Forecast-Informed Deep Learning Architecture for Flood Mitigation](https://doi.org/10.1609/aaai.v39i27.35059)
- [Deep Learning and Foundation Models for Weather Prediction: A Survey](https://doi.org/10.48550/arXiv.2501.06907)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)

19,703 examples and 24 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 12182 | Continuous target |
| validation | 3514 | Continuous target |
| test | 3941 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 0.29205 | 0.36604 | +25.34% |
| rmse | 0.43367 | 0.50265 | +15.91% |
| r2 | 0.98895 | 0.98515 | -0.38% |
| parameters | 25 | 3.2624e+05 | |
| training_seconds | 0.022063 | 36.097 | |
| cpu_seconds | 0.03125 | 33.562 | |
| batch_inference_seconds | 0.00037232 | 0.22995 | |
| post_fit_rss_mib | 266.9 | 352.82 | |
| process_peak_mib | 288.03 | 352.82 | |

Train, validation and test RMSE for the baseline are 0.321, 0.465 and 0.434. The corresponding neural scores are 0.343, 0.481 and 0.503. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F539` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out RMSE was 1.3714 for the tree and 0.5027 for the neural model.
