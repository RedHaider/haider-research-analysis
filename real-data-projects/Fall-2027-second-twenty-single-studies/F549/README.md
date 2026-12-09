# Gas sensor classification after batch drift

Adnan Siraj Rakin · F549

## Research connection

Compare the accuracy and compute of two model families under later-batch shift. This is a CPU benchmark using measured sensor features, without an on-device deployment or feature-reprogramming procedure.

Selected reference — [RepNet: Efficient On-Device Learning via Feature Reprogramming](https://doi.org/10.1109/CVPR52688.2022.01196)

Other papers listed in the tracker

- [Robust Machine Learning via Privacy/ Rate-Distortion Theory](https://doi.org/10.1109/ISIT45174.2021.9517751)
- [ResSFL: A Resistance Transfer Framework for Defending Model Inversion Attack in Split Federated Learning](https://doi.org/10.1109/CVPR52688.2022.00995)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset)

13,910 examples and 128 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5933 | 4375 / 1558 |
| validation | 3907 | 3134 / 773 |
| test | 4070 | 3392 / 678 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.75197 | 0.70015 | -6.89% |
| precision | 0.80952 | 0.71189 | -12.06% |
| recall | 0.70206 | 0.68879 | -1.89% |
| accuracy | 0.92285 | 0.90172 | -2.29% |
| auroc | 0.83744 | 0.91877 | +9.71% |
| average_precision | 0.69845 | 0.76604 | +9.68% |
| brier | 0.07077 | 0.091156 | +28.81% |
| parameters | 129 | 2.2848e+05 | |
| training_seconds | 0.77432 | 9.5955 | |
| cpu_seconds | 0.75 | 7.7969 | |
| batch_inference_seconds | 0.0060717 | 0.062098 | |
| post_fit_rss_mib | 271.1 | 342.09 | |
| process_peak_mib | 305.96 | 343.99 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[3280, 112], [202, 476]] to [[3203, 189], [211, 467]]. The neural model changes false positives by +77 and false negatives by +9.
Validation-selected thresholds are 0.375 and 0.100.

Train, validation and test F1 for the baseline are 0.984, 0.952 and 0.752. The corresponding neural scores are 0.981, 0.897 and 0.700. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F549` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.6882 for the tree and 0.7001 for the neural model.
