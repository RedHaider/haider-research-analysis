# Retinal severity recognition under pixel noise

Siyu Huang · F426

## Research connection

The ophthalmology foundation-model paper motivates image recognition stress tests. This benchmark uses one image modality with a binary severity cutoff.

Selected reference — [A multimodal visual-language foundation model for computational ophthalmology](https://doi.org/10.1038/s41746-025-01772-2)

Other papers listed in the tracker

- [Contour Primitive of Interest Extraction Network Based on One-Shot Learning for Object-Agnostic Vision Measurement](https://doi.org/10.1109/ICRA48506.2021.9561168)
- [Making Your First Choice: To Address Cold Start Problem in Vision Active Learning](https://doi.org/10.48550/arXiv.2210.02442)

## Dataset and split

[Public data source](https://medmnist.com/)

Use release train, validation and test partitions. Sample within each partition, scale pixels to [0, 1], and average RGB channels where present. This is a benchmark split without external-site validation.

The prepared dataset contains 1,600 examples and 784 model inputs. The three partitions use 1,600 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 1080 | 820 / 260 |
| validation | 120 | 94 / 26 |
| test | 400 | 312 / 88 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.45955 | 0.44099 | -4.04% |
| precision | 0.32127 | 0.30342 | -5.56% |
| recall | 0.80682 | 0.80682 | +0.00% |
| accuracy | 0.5825 | 0.55 | -5.58% |
| auroc | 0.7178 | 0.69169 | -3.64% |
| average_precision | 0.39522 | 0.34449 | -12.84% |
| brier | 0.20714 | 0.2289 | +10.50% |
| parameters | 785 | 1.2979e+05 | |
| training_seconds | 0.86674 | 8.298 | |
| cpu_seconds | 0.85938 | 6.8438 | |
| batch_inference_seconds | 0.0045958 | 0.075759 | |
| post_fit_rss_mib | 269.05 | 375.59 | |
| process_peak_mib | 286.19 | 375.6 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[162, 150], [17, 71]] to [[149, 163], [17, 71]]. The neural model changes false positives by +13 and false negatives by +0.
Validation-selected thresholds are 0.325 and 0.475.

Held-out F1 declined (0.4595 to 0.4410). The neural fit took 9.6 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.564, 0.523 and 0.460. The corresponding neural scores are 0.457, 0.495 and 0.441. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F426` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
