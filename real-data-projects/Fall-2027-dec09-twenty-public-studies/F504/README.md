# Classification of an underrepresented gas under batch drift

Latifur Khan · F504

## Research connection

Continual stream mining motivates a later-batch test. Fit on early gas batches and evaluate one gas type on later observations. No continual updates or adversarial representation learning are performed.

Selected reference — [Few-Sample and Adversarial Representation Learning for Continual Stream Mining](https://doi.org/10.1145/3366423.3380153)

Other papers listed in the tracker

- [Few Sample Learning without Data Storage for Lifelong Stream Mining (Student Abstract)](https://doi.org/10.1609/aaai.v34i10.7253)
- [CLEAR: Contrastive-Prototype Learning with Drift Estimation for Resource Constrained Stream Mining](https://doi.org/10.1145/3442381.3449820)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset)

13,910 examples and 128 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5933 | 5387 / 546 |
| validation | 3907 | 3321 / 586 |
| test | 4070 | 3369 / 701 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.63575 | 0.53145 | -16.41% |
| precision | 0.5225 | 0.41058 | -21.42% |
| recall | 0.8117 | 0.75321 | -7.21% |
| accuracy | 0.8398 | 0.77125 | -8.16% |
| auroc | 0.90295 | 0.82012 | -9.17% |
| average_precision | 0.71726 | 0.36077 | -49.70% |
| brier | 0.10043 | 0.22294 | +121.98% |
| parameters | 129 | 2.2848e+05 | |
| training_seconds | 0.39186 | 7.8854 | |
| cpu_seconds | 0.39062 | 6.625 | |
| batch_inference_seconds | 0.0063951 | 0.089172 | |
| post_fit_rss_mib | 274.82 | 346.31 | |
| process_peak_mib | 309.61 | 348.2 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[2849, 520], [132, 569]] to [[2611, 758], [173, 528]]. The neural model changes false positives by +238 and false negatives by +41.
Validation-selected thresholds are 0.125 and 0.750.

Train, validation and test F1 for the baseline are 0.966, 0.962 and 0.636. The corresponding neural scores are 0.928, 0.899 and 0.531. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F504` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.5419 for the tree and 0.5315 for the neural model.
