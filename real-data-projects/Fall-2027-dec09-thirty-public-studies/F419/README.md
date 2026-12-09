# Identify shirts under test-time pixel noise

Christopher Rasmussen · F419

## Research connection

The fine-grained recognition paper motivates discrimination among similar clothing categories. This benchmark has image labels without object boxes.

Selected reference — [Towards Fine-Grained Recognition: Joint Learning for Object Detection and Fine-Grained Classification](https://doi.org/10.1007/978-3-030-33723-0_27)

Other papers listed in the tracker

- [History-Conditioned Spatio-Temporal Visual Token Pruning for Efficient Vision-Language Navigation](https://doi.org/10.48550/arXiv.2603.06480)
- [Infant Video Interaction Recognition Using Monocular Depth Estimation](https://doi.org/10.1007/978-3-031-77392-1_12)

## Dataset and split

[Public data source](https://github.com/zalandoresearch/fashion-mnist)

Sample the official splits. Train and validate on separate subsets of the training release, and test on the official test release. Images are grayscale.

The prepared dataset contains 8,200 examples and 784 model inputs. The three partitions use 8,200 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5100 | 4597 / 503 |
| validation | 1300 | 1164 / 136 |
| test | 1800 | 1626 / 174 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.37931 | 0.32176 | -15.17% |
| precision | 0.47414 | 0.20145 | -57.51% |
| recall | 0.31609 | 0.79885 | +152.73% |
| accuracy | 0.9 | 0.67444 | -25.06% |
| auroc | 0.88645 | 0.79961 | -9.80% |
| average_precision | 0.41988 | 0.24585 | -41.45% |
| brier | 0.10622 | 0.3438 | +223.69% |
| parameters | 785 | 1.2979e+05 | |
| training_seconds | 6.3907 | 43.471 | |
| cpu_seconds | 6.1875 | 40.797 | |
| batch_inference_seconds | 0.016849 | 0.33918 | |
| post_fit_rss_mib | 290.38 | 406.52 | |
| process_peak_mib | 402.94 | 410.46 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1565, 61], [119, 55]] to [[1075, 551], [35, 139]]. The neural model changes false positives by +490 and false negatives by -84.
Validation-selected thresholds are 0.825 and 0.750.

Held-out F1 declined (0.3793 to 0.3218). The neural fit took 6.8 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.669, 0.651 and 0.379. The corresponding neural scores are 0.468, 0.493 and 0.322. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F419` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
