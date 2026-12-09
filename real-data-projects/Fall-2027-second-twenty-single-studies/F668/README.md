# Recovery of a center pixel under streak corruption

Sen Lin · F668

## Research connection

Add stripe noise to neighboring measurements while preserving the target value. This is a limited restoration proxy for rain removal. There are no outdoor photographs, video, or full-frame restoration metrics.

Selected reference — [Two-stage progressive residual learning network for rain streak removal](https://doi.org/10.1007/s11760-025-04430-y)

Other papers listed in the tracker

- [More Than Memory Savings: Zeroth-Order Optimization Mitigates Forgetting in Continual Learning](https://doi.org/10.48550/arXiv.2510.21019)
- [Towards Fast Safe Online Reinforcement Learning via Policy Finetuning](https://openreview.net/forum?id=1SO7vmLFUq)

## Dataset and split

[Public data source](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

1,797 examples and 64 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 1077 | Continuous target |
| validation | 270 | Continuous target |
| test | 450 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 0.16947 | 0.20003 | +18.03% |
| rmse | 0.21392 | 0.24911 | +16.45% |
| r2 | 0.69479 | 0.58611 | -15.64% |
| parameters | 65 | 1.2979e+05 | |
| training_seconds | 0.01118 | 7.3269 | |
| cpu_seconds | 0.015625 | 6.3438 | |
| batch_inference_seconds | 0.00026576 | 0.024637 | |
| post_fit_rss_mib | 260.51 | 349 | |
| process_peak_mib | 260.52 | 349 | |

Train, validation and test RMSE for the baseline are 0.203, 0.200 and 0.214. The corresponding neural scores are 0.246, 0.245 and 0.249. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F668` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
