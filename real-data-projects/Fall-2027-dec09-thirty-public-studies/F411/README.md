# Histology tissue classification with occluded patches

Sheida Nabavi · F411

## Research connection

The prostate grading paper motivates learning from histology. This benchmark uses colorectal tissue patches and studies patch classification rather than grading.

Selected reference — [Weakly-supervised deep learning model for prostate cancer diagnosis and Gleason grading of histopathology images](https://doi.org/10.1016/j.bspc.2024.106351)

Other papers listed in the tracker

- [scGEMOC, A Graph Embedded Contrastive Learning Single-cell Multiomics Clustering Model](https://doi.org/10.1109/BIBM58861.2023.10385267)
- [Robust Training of Deep Learning Models for Mammogram Classification](https://doi.org/10.1109/ISBI60581.2025.10980787)

## Dataset and split

[Public data source](https://medmnist.com/)

Use release train, validation and test partitions. Sample within each partition, scale pixels to [0, 1], and average RGB channels where present. This is a benchmark split without external-site validation.

The prepared dataset contains 9,900 examples and 784 model inputs. The three partitions use 9,900 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 6200 | 5569 / 631 |
| validation | 1500 | 1345 / 155 |
| test | 2200 | 1770 / 430 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.93483 | 0.93556 | +0.08% |
| precision | 0.90435 | 0.89574 | -0.95% |
| recall | 0.96744 | 0.97907 | +1.20% |
| accuracy | 0.97364 | 0.97364 | +0.00% |
| auroc | 0.99635 | 0.99656 | +0.02% |
| average_precision | 0.98498 | 0.98089 | -0.42% |
| brier | 0.031964 | 0.038531 | +20.54% |
| parameters | 785 | 1.2979e+05 | |
| training_seconds | 4.657 | 178.14 | |
| cpu_seconds | 4.5781 | 172.73 | |
| batch_inference_seconds | 0.014764 | 1.4875 | |
| post_fit_rss_mib | 292.21 | 469.39 | |
| process_peak_mib | 574.63 | 574.63 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1726, 44], [14, 416]] to [[1721, 49], [9, 421]]. The neural model changes false positives by +5 and false negatives by -5.
Validation-selected thresholds are 0.725 and 0.900.

Held-out F1 improved (0.9348 to 0.9356). The neural fit took 38.3 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.783, 0.756 and 0.935. The corresponding neural scores are 0.791, 0.789 and 0.936. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F411` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
