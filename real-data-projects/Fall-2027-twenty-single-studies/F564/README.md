# Prediction of masked pixels from neighboring observations

Cameron Musco · F564

## Research connection

Mask two central pixels and train to recover one target using the remaining pixels. Compare nonlinear prediction with fixed spatial interpolation. This is a supervised matrix-recovery proxy without an adaptive query budget.

Selected reference — [Query Efficient Structured Matrix Learning](https://doi.org/10.48550/arXiv.2507.19290)

Other papers listed in the tracker

- [Intervention Efficient Algorithms for Approximate Learning of Causal Graphs](https://proceedings.mlr.press/v132/addanki21a.html)
- [Near-Optimal Consistency-Robustness Trade-Offs for Learning-Augmented Online Knapsack Problems](https://openreview.net/forum?id=AhumZOmTDf)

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
| mae | 0.15681 | 0.19598 | +24.98% |
| rmse | 0.19965 | 0.24113 | +20.78% |
| r2 | 0.73416 | 0.61219 | -16.61% |
| parameters | 65 | 1.2979e+05 | |
| training_seconds | 0.035798 | 9.1365 | |
| cpu_seconds | 0.03125 | 7.2344 | |
| batch_inference_seconds | 0.000256 | 0.03993 | |
| post_fit_rss_mib | 260.49 | 349.18 | |
| process_peak_mib | 260.5 | 349.34 | |

Train, validation and test RMSE for the baseline are 0.191, 0.189 and 0.200. The corresponding neural scores are 0.239, 0.236 and 0.241. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F564` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
