# Forecast outdoor humidity over the next two hours

Christian Skalka · F638

## Research connection

Resource-constrained sensing work motivates comparing prediction quality and compute on an environmental series. The run evaluates forecasting without implementing sensor control or genetic programming.

Selected reference — [A Genetic Programming Approach to Cost-Sensitive Control in Resource Constrained Sensor Systems](https://doi.org/10.1145/2739480.2754751)

Other papers listed in the tracker

- [SpartanRPC: Remote Procedure Call Authorization in Wireless Sensor Networks](https://doi.org/10.1145/2644809)
- [Methods for Host-based Intrusion Detection with Deep Learning](https://doi.org/10.1145/3461462)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)

19,700 examples and 24 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 11981 | Continuous target |
| validation | 3707 | Continuous target |
| test | 3940 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 2.6837 | 2.6826 | -0.04% |
| rmse | 3.5708 | 3.5462 | -0.69% |
| r2 | 0.96323 | 0.96373 | +0.05% |
| parameters | 25 | 3.2624e+05 | |
| training_seconds | 0.020688 | 26.91 | |
| cpu_seconds | 0.03125 | 25.797 | |
| batch_inference_seconds | 0.00052866 | 0.18501 | |
| post_fit_rss_mib | 270.12 | 352.46 | |
| process_peak_mib | 291.18 | 355.84 | |

Train, validation and test RMSE for the baseline are 2.839, 3.730 and 3.571. The corresponding neural scores are 2.791, 3.718 and 3.546. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F638` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out RMSE was 7.1032 for the tree and 3.5462 for the neural model.
