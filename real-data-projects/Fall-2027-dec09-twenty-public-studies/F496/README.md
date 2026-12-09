# House value regression with geographically separated holdouts

Peyman Najafirad · F496

## Research connection

The housing-price paper motivates checking geographic generalization. Compare residential value prediction across California latitude bands. Without protected-group labels this does not evaluate fairness.

Selected reference — [Machine Learning Fairness in House Price Prediction: A Case Study of America's Expanding Metropolises](https://doi.org/10.48550/arXiv.2505.01591)

Other papers listed in the tracker

- [ZRG: A High Resolution 3D Residential Rooftop Geometry Dataset for Machine Learning](https://doi.org/10.48550/arXiv.2304.13219)
- [Deciphering Textual Authenticity: A Generalized Strategy through the Lens of Large Language Semantics for Detecting Human vs. Machine-Generated Text](https://www.usenix.org/conference/usenixsecurity24/presentation/bethany)

## Dataset and split

[Public data source](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)

20,640 examples and 8 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 12424 | Continuous target |
| validation | 2930 | Continuous target |
| test | 5286 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 0.60013 | 0.56285 | -6.21% |
| rmse | 0.82862 | 0.71153 | -14.13% |
| r2 | 0.41518 | 0.56878 | +37.00% |
| parameters | 9 | 2.0928e+05 | |
| training_seconds | 0.036607 | 20.253 | |
| cpu_seconds | 0.015625 | 18.203 | |
| batch_inference_seconds | 0.00061374 | 0.10728 | |
| post_fit_rss_mib | 263.62 | 338.72 | |
| process_peak_mib | 265.84 | 342.06 | |

Train, validation and test RMSE for the baseline are 0.740, 0.687 and 0.829. The corresponding neural scores are 0.537, 0.574 and 0.712. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F496` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out RMSE was 0.8460 for the tree and 0.7115 for the neural model.
