# Rare-class sensor recognition with limited positive labels

Tianyang Wang · F532

## Research connection

Bearing health monitoring motivates classifying signals under operational drift. Gas sensors substitute for bearing vibration, so the study makes no machinery claims. Use only 120 positive training examples to test a label-scarce sensor-drift task. Validation and test keep their natural class distributions.

Selected reference — [Multi-scale dynamic graph mutual information network for planet bearing health monitoring under imbalanced data](https://doi.org/10.1016/j.aei.2024.103096)

Other papers listed in the tracker

- [A Comprehensive Survey and Guide to Multimodal Large Language Models in Vision-Language Tasks](https://doi.org/10.48550/arXiv.2411.06284)
- [Mitigating Image Captioning Hallucinations in Vision-Language Models](https://doi.org/10.48550/arXiv.2505.03420)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset)

Train on batches 1–6, validate on batches 7–8 and test on batches 9–10. Later batches can differ in both sensor behavior and label prevalence.

The prepared dataset contains 13,910 examples and 128 model inputs. The three partitions use 13,484 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5507 | 5387 / 120 |
| validation | 3907 | 3321 / 586 |
| test | 4070 | 3369 / 701 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.6582 | 0.54351 | -17.42% |
| precision | 0.55286 | 0.41224 | -25.43% |
| recall | 0.81312 | 0.79743 | -1.93% |
| accuracy | 0.85455 | 0.76929 | -9.98% |
| auroc | 0.92673 | 0.82108 | -11.40% |
| average_precision | 0.77026 | 0.35214 | -54.28% |
| brier | 0.081017 | 0.31055 | +283.31% |
| parameters | 129 | 2.2848e+05 | |
| training_seconds | 0.29684 | 6.9674 | |
| cpu_seconds | 0.29688 | 5.7656 | |
| batch_inference_seconds | 0.0043849 | 0.05022 | |
| post_fit_rss_mib | 274.67 | 347.07 | |
| process_peak_mib | 309.39 | 348.97 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[2908, 461], [131, 570]] to [[2572, 797], [142, 559]]. The neural model changes false positives by +336 and false negatives by +11.
Validation-selected thresholds are 0.275 and 0.900.

Held-out F1 declined (0.6582 to 0.5435). The neural fit took 23.5 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.902, 0.935 and 0.658. The corresponding neural scores are 0.665, 0.853 and 0.544. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F532` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.4328 for the tree and 0.5435 for the neural model.
