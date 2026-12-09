# Classification on downsampled public ultrasound images

Xiaolei Huang · F657

## Research connection

The source uses transferred features for chest radiographs. This benchmark uses ultrasound and tests a controlled resolution constraint. It does not use radiology report pretraining or establish clinical performance.

Selected reference — [Improved Disease Classification in Chest X-Rays with Transferred Features from Report Generation](https://doi.org/10.1007/978-3-030-20351-1_10)

Other papers listed in the tracker

- [3D-CNN-SPP: A Patient Risk Prediction System From Electronic Health Records via 3D CNN and Spatial Pyramid Pooling](https://doi.org/10.1109/TETCI.2019.2960474)
- [Multimodal Recurrent Model with Attention for Automated Radiology Report Generation](https://doi.org/10.1007/978-3-030-00928-1_52)

## Dataset and split

[Public data source](https://medmnist.com/)

780 examples and 196 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 546 | 147 / 399 |
| validation | 78 | 21 / 57 |
| test | 156 | 42 / 114 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.85124 | 0.85714 | +0.69% |
| precision | 0.80469 | 0.75 | -6.80% |
| recall | 0.90351 | 1 | +10.68% |
| accuracy | 0.76923 | 0.75641 | -1.67% |
| auroc | 0.8043 | 0.77423 | -3.74% |
| average_precision | 0.90868 | 0.86667 | -4.62% |
| brier | 0.1686 | 0.18973 | +12.54% |
| parameters | 197 | 1.2979e+05 | |
| training_seconds | 0.060318 | 8.2069 | |
| cpu_seconds | 0.0625 | 7.2188 | |
| batch_inference_seconds | 0.00022256 | 0.029476 | |
| post_fit_rss_mib | 259.82 | 376.11 | |
| process_peak_mib | 267.1 | 376.81 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[17, 25], [11, 103]] to [[4, 38], [0, 114]]. The neural model changes false positives by +13 and false negatives by -11.
Validation-selected thresholds are 0.275 and 0.200.

Train, validation and test F1 for the baseline are 0.918, 0.900 and 0.851. The corresponding neural scores are 0.854, 0.891 and 0.857. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F657` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
