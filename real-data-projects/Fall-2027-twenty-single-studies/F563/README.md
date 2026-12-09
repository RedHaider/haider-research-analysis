# Ultrasound prediction under changes in image quality

David Jensen · F563

## Research connection

Train and validate on clean images and evaluate on an official test split with fixed Gaussian noise. This studies image degradation. There is no second modality or evidence-conflict manipulation.

Selected reference — [Challenges in Understanding Modality Conflict in Vision-Language Models](https://doi.org/10.48550/arXiv.2509.02805)

Other papers listed in the tracker

- [A new lower bound on graph gonality](https://doi.org/10.1016/j.dam.2021.11.003)
- [Fault Adaptive Mission Planning: Increasing Useful-Life and Reducing Downtime Through Condition-Based Decision-Making](https://doi.org/10.1115/1.4047354)

## Dataset and split

[Public data source](https://medmnist.com/)

780 examples and 784 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 546 | 147 / 399 |
| validation | 78 | 21 / 57 |
| test | 156 | 42 / 114 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.75576 | 0.85283 | +12.84% |
| precision | 0.79612 | 0.74834 | -6.00% |
| recall | 0.7193 | 0.99123 | +37.80% |
| accuracy | 0.66026 | 0.75 | +13.59% |
| auroc | 0.67586 | 0.77068 | +14.03% |
| average_precision | 0.859 | 0.86446 | +0.64% |
| brier | 0.28051 | 0.18337 | -34.63% |
| parameters | 785 | 1.2979e+05 | |
| training_seconds | 0.41703 | 23.366 | |
| cpu_seconds | 0.375 | 20.984 | |
| batch_inference_seconds | 0.00086208 | 0.15569 | |
| post_fit_rss_mib | 263.99 | 414.59 | |
| process_peak_mib | 272.06 | 452.73 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[21, 21], [32, 82]] to [[4, 38], [1, 113]]. The neural model changes false positives by +17 and false negatives by -31.
Validation-selected thresholds are 0.525 and 0.225.

Train, validation and test F1 for the baseline are 0.986, 0.912 and 0.756. The corresponding neural scores are 0.857, 0.891 and 0.853. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F563` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
