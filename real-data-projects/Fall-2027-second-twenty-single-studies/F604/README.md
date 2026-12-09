# Short-horizon household lighting demand prediction

Wolfgang Banzhaf · F604

## Research connection

Test generalization of nonlinear features on a chronological regression holdout. The experiment does not implement evolutionary feature search or its complexity objective.

Selected reference — [Adaptive complexity knee point selection in multi-objective genetic programming for improving generalization of evolutionary feature construction in regression](https://doi.org/10.1007/s10710-025-09525-6)

Other papers listed in the tracker

- [Modular Multitree Genetic Programming for Evolutionary Feature Construction for Regression](https://doi.org/10.1109/TEVC.2023.3318638)
- [Bias-Variance Decomposition: An Effective Tool to Improve Generalization of Genetic Programming-based Evolutionary Feature Construction for Regression](https://doi.org/10.1145/3638529.3654075)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)

19,709 examples and 24 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 12192 | Continuous target |
| validation | 3521 | Continuous target |
| test | 3942 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 1.9255 | 1.759 | -8.65% |
| rmse | 3.232 | 3.1474 | -2.62% |
| r2 | 0.57082 | 0.593 | +3.89% |
| parameters | 25 | 3.2624e+05 | |
| training_seconds | 0.016439 | 19.426 | |
| cpu_seconds | 0 | 18.438 | |
| batch_inference_seconds | 0.0002889 | 0.2165 | |
| post_fit_rss_mib | 267.1 | 352.74 | |
| process_peak_mib | 288.2 | 352.74 | |

Train, validation and test RMSE for the baseline are 4.603, 3.604 and 3.232. The corresponding neural scores are 4.533, 3.602 and 3.147. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F604` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out RMSE was 3.0337 for the tree and 3.1474 for the neural model.
