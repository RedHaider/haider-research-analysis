# Short-horizon outdoor temperature forecasting

Jianwu Wang · F520

## Research connection

The cloud-retrieval paper motivates comparing learned predictors on environmental measurements. The dataset has household weather observations. No cloud-property or satellite retrieval claims follow.

Selected reference — [Deep Learning Approaches for Cloud Property Retrieval: Comparing Foundation Model Fine-Tuning with Training From Scratch](https://doi.org/10.1109/ICDMW69685.2025.00360)

Other papers listed in the tracker

- [A novel model-data-driven sample generation approach for bearing fault diagnosis under imbalanced data conditions](https://doi.org/10.1016/j.engappai.2026.114718)
- [Identifying plant disease and severity from leaves: A deep multitask learning framework using triple-branch Swin Transformer and deep supervision](https://doi.org/10.1016/j.compag.2023.107809)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)

19,707 examples and 24 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 11992 | Continuous target |
| validation | 3715 | Continuous target |
| test | 3942 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 0.16407 | 0.21608 | +31.70% |
| rmse | 0.25259 | 0.30111 | +19.21% |
| r2 | 0.99741 | 0.99631 | -0.11% |
| parameters | 25 | 3.2624e+05 | |
| training_seconds | 0.022856 | 32.713 | |
| cpu_seconds | 0.015625 | 30.844 | |
| batch_inference_seconds | 0.00032276 | 0.16835 | |
| post_fit_rss_mib | 270.48 | 352.3 | |
| process_peak_mib | 291.71 | 355.69 | |

Train, validation and test RMSE for the baseline are 0.193, 0.287 and 0.253. The corresponding neural scores are 0.208, 0.312 and 0.301. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F520` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out RMSE was 1.6491 for the tree and 0.3011 for the neural model.
