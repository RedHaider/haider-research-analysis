# How far can surface patterns classify text?

Paul Fodor · F556

## Research connection

Replace letters and digits with their character categories and retain whitespace and punctuation. This tests form-based prediction on real text rather than formal-language recognition.

Selected reference — [MLRegTest: A Benchmark for the Machine Learning of Regular Languages](https://jmlr.org/papers/v25/23-0518.html)

Other papers listed in the tracker

- [Knowledge Authoring for Rule-Based Reasoning](https://doi.org/10.1007/978-3-030-02671-4_28)
- [Knowledge Authoring for Rules and Actions](https://doi.org/10.48550/arXiv.2305.07763)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

5,129 examples and 1,197 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 3076 | 2704 / 372 |
| validation | 770 | 677 / 93 |
| test | 1283 | 1128 / 155 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.92 | 0.88535 | -3.77% |
| precision | 0.95172 | 0.87421 | -8.14% |
| recall | 0.89032 | 0.89677 | +0.72% |
| accuracy | 0.98129 | 0.97194 | -0.95% |
| auroc | 0.98455 | 0.98405 | -0.05% |
| average_precision | 0.96016 | 0.9508 | -0.97% |
| brier | 0.019917 | 0.027419 | +37.67% |
| parameters | 1198 | 3.9952e+05 | |
| training_seconds | 0.55976 | 8.936 | |
| cpu_seconds | 0.5625 | 6.5781 | |
| batch_inference_seconds | 0.012976 | 0.051181 | |
| post_fit_rss_mib | 288.98 | 364.39 | |
| process_peak_mib | 375.24 | 375.24 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1121, 7], [17, 138]] to [[1108, 20], [16, 139]]. The neural model changes false positives by +13 and false negatives by -1.
Validation-selected thresholds are 0.725 and 0.675.

Train, validation and test F1 for the baseline are 0.967, 0.907 and 0.920. The corresponding neural scores are 0.945, 0.901 and 0.885. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F556` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
