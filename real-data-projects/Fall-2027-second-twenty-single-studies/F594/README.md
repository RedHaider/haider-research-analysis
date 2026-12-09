# Reconstruct a hidden pixel region in handwritten images

Mike Kirby · F594

## Research connection

Hide a fixed central patch and predict one withheld pixel from the remaining image. This exercises observed-entry recovery without Bayesian tensor decomposition or uncertainty claims.

Selected reference — [Functional Bayesian Tucker Decomposition for Continuous-indexed Tensor Data](https://openreview.net/forum?id=ZWyZeqE928)

Other papers listed in the tracker

- [HyResPINNs: A Hybrid Residual Physics-Informed Neural Network Architecture Designed to Balance Expressiveness and Trainability](https://openreview.net/forum?id=et9WkjkqAw)
- [Streaming Factor Trajectory Learning for Temporal Tensor Decomposition](https://papers.nips.cc/paper_files/paper/2023/hash/b231d91e700c465dfdd6116d091a4194-Abstract-Conference.html)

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
| mae | 0.25624 | 0.25853 | +0.90% |
| rmse | 0.30543 | 0.3076 | +0.71% |
| r2 | 0.37781 | 0.36891 | -2.35% |
| parameters | 65 | 1.2979e+05 | |
| training_seconds | 0.0085246 | 7.8335 | |
| cpu_seconds | 0.015625 | 6.4844 | |
| batch_inference_seconds | 0.00010088 | 0.042123 | |
| post_fit_rss_mib | 260.91 | 348.68 | |
| process_peak_mib | 260.92 | 348.86 | |

Train, validation and test RMSE for the baseline are 0.293, 0.289 and 0.305. The corresponding neural scores are 0.302, 0.294 and 0.308. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F594` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
