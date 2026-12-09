# Gas recognition under drift using transient response features

Abolfazl Razi · F433

## Research connection

The time-series classification paper motivates robust recognition. This comparator uses precomputed sensor descriptors and does not implement its Fisher constraint. Use transient sensor descriptors and exclude the two steady-state descriptors per sensor. Compare held-out later batches.

Selected reference — [FIC-TSC: Learning Time Series Classification with Fisher Information Constraint](https://openreview.net/forum?id=Dr8msCnFYw)

Other papers listed in the tracker

- [Factorized Transport Alignment for Multimodal and Multiview E-commerce Representation Learning](https://doi.org/10.1145/3773966.3779367)
- [Toward Effective Reinforcement Learning Fine-Tuning for Medical VQA in Vision-Language Models](https://doi.org/10.48550/arXiv.2505.13973)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset)

Train on batches 1–6, validate on batches 7–8 and test on batches 9–10. Later batches can differ in both sensor behavior and label prevalence.

The prepared dataset contains 13,910 examples and 96 model inputs. The three partitions use 13,910 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5933 | 4708 / 1225 |
| validation | 3907 | 3228 / 679 |
| test | 4070 | 3409 / 661 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.86185 | 0.66263 | -23.12% |
| precision | 0.81793 | 0.59709 | -27.00% |
| recall | 0.91074 | 0.74433 | -18.27% |
| accuracy | 0.95258 | 0.8769 | -7.94% |
| auroc | 0.99352 | 0.88701 | -10.72% |
| average_precision | 0.96458 | 0.80477 | -16.57% |
| brier | 0.054407 | 0.12364 | +127.24% |
| parameters | 97 | 2.2336e+05 | |
| training_seconds | 0.85088 | 21.267 | |
| cpu_seconds | 0.78125 | 12.156 | |
| batch_inference_seconds | 0.0086636 | 0.10501 | |
| post_fit_rss_mib | 273 | 344.29 | |
| process_peak_mib | 309.31 | 346.18 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[3275, 134], [59, 602]] to [[3077, 332], [169, 492]]. The neural model changes false positives by +198 and false negatives by +110.
Validation-selected thresholds are 0.525 and 0.650.

Held-out F1 declined (0.8618 to 0.6626). The neural fit took 25.0 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.961, 0.996 and 0.862. The corresponding neural scores are 0.998, 0.999 and 0.663. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F433` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.5046 for the tree and 0.6626 for the neural model.
