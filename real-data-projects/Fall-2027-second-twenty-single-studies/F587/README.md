# Classification using punctuation and word-shape evidence

Benjie Wang · F587

## Research connection

Replace alphabetical tokens with their lengths and keep punctuation tokens. This tests restricted representations for text classification, with no language continuation modeling.

Selected reference — [Learning Tractable Distributions Of Language Model Continuations](https://doi.org/10.48550/arXiv.2511.16054)

Other papers listed in the tracker

- [Compositional Probabilistic and Causal Inference using Tractable Circuit Models](https://proceedings.mlr.press/v206/wang23o.html)
- [Tractable Uncertainty for Structure Learning](https://proceedings.mlr.press/v162/wang22ad.html)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

5,151 examples and 1,536 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 3090 | 2705 / 385 |
| validation | 773 | 677 / 96 |
| test | 1288 | 1127 / 161 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.91148 | 0.93204 | +2.26% |
| precision | 0.96528 | 0.97297 | +0.80% |
| recall | 0.86335 | 0.89441 | +3.60% |
| accuracy | 0.97904 | 0.9837 | +0.48% |
| auroc | 0.9883 | 0.97674 | -1.17% |
| average_precision | 0.95972 | 0.95013 | -1.00% |
| brier | 0.03263 | 0.018397 | -43.62% |
| parameters | 1537 | 4.5376e+05 | |
| training_seconds | 0.44581 | 7.7735 | |
| cpu_seconds | 0.4375 | 6.6719 | |
| batch_inference_seconds | 0.011554 | 0.047587 | |
| post_fit_rss_mib | 296.41 | 371.86 | |
| process_peak_mib | 407.7 | 407.7 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1122, 5], [22, 139]] to [[1123, 4], [17, 144]]. The neural model changes false positives by -1 and false negatives by -5.
Validation-selected thresholds are 0.600 and 0.650.

Train, validation and test F1 for the baseline are 0.956, 0.962 and 0.911. The corresponding neural scores are 0.972, 0.942 and 0.932. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F587` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
