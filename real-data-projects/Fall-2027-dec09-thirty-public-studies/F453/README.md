# CT image recognition after downsampling

Jieyang Chen · F453

## Research connection

Scientific compression motivates checking whether lower image resolution preserves downstream recognition. This measures task performance under downsampling, without measuring codec bitrate.

Selected reference — [Scalable Hybrid Learning Techniques for Scientific Data Compression](https://doi.org/10.1109/TPDS.2025.3623935)

Other papers listed in the tracker

- [RAPIDS: Reconciling Availability, Accuracy, and Performance in Managing Geo-Distributed Scientific Data](https://doi.org/10.1145/3588195.3592983)
- [Improving Progressive Retrieval for HPC Scientific Data using Deep Neural Network](https://doi.org/10.1109/ICDE55515.2023.00209)

## Dataset and split

[Public data source](https://medmnist.com/)

Use release train, validation and test partitions. Sample within each partition, scale pixels to [0, 1], and average RGB channels where present. This is a benchmark split without external-site validation.

The prepared dataset contains 9,900 examples and 196 model inputs. The three partitions use 9,900 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 6200 | 5501 / 699 |
| validation | 1500 | 1372 / 128 |
| test | 2200 | 1972 / 228 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.40959 | 0.54406 | +32.83% |
| precision | 0.3535 | 0.48299 | +36.63% |
| recall | 0.48684 | 0.62281 | +27.93% |
| accuracy | 0.85455 | 0.89182 | +4.36% |
| auroc | 0.79613 | 0.87901 | +10.41% |
| average_precision | 0.34317 | 0.57212 | +66.72% |
| brier | 0.18425 | 0.12009 | -34.82% |
| parameters | 197 | 1.2979e+05 | |
| training_seconds | 0.61404 | 52.623 | |
| cpu_seconds | 0.60938 | 49.516 | |
| batch_inference_seconds | 0.0045358 | 0.43165 | |
| post_fit_rss_mib | 270.32 | 386.94 | |
| process_peak_mib | 325.01 | 388.11 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1769, 203], [117, 111]] to [[1820, 152], [86, 142]]. The neural model changes false positives by -51 and false negatives by -31.
Validation-selected thresholds are 0.725 and 0.700.

Held-out F1 improved (0.4096 to 0.5441). The neural fit took 85.7 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.514, 0.608 and 0.410. The corresponding neural scores are 0.668, 0.812 and 0.544. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F453` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
