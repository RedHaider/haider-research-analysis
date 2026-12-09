# Image triage for streamed frames

Sharma Chakravarthy · F400

## Research connection

The video-stream paper motivates low-cost image triage before downstream analysis. Fashion-MNIST provides still frames and cannot measure queueing or video throughput.

Selected reference — [Adapting Stream Processing Framework for Video Analysis](https://doi.org/10.1016/j.procs.2015.05.372)

Other papers listed in the tracker

- [Query processing on large graphs: Approaches to scalability and response time trade offs](https://doi.org/10.1016/j.datak.2019.101736)
- [Query Processing on Large Graphs: Scalability Through Partitioning](https://doi.org/10.1007/978-3-319-98539-8_21)

## Dataset and split

[Public data source](https://github.com/zalandoresearch/fashion-mnist)

Sample the official splits. Train and validate on separate subsets of the training release, and test on the official test release. Images are grayscale.

The prepared dataset contains 8,200 examples and 784 model inputs. The three partitions use 8,200 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5100 | 4591 / 509 |
| validation | 1300 | 1160 / 140 |
| test | 1800 | 1609 / 191 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.91667 | 0.95116 | +3.76% |
| precision | 0.91192 | 0.93434 | +2.46% |
| recall | 0.92147 | 0.96859 | +5.11% |
| accuracy | 0.98222 | 0.98944 | +0.74% |
| auroc | 0.99442 | 0.99677 | +0.24% |
| average_precision | 0.95948 | 0.9792 | +2.06% |
| brier | 0.01636 | 0.032367 | +97.84% |
| parameters | 785 | 1.2979e+05 | |
| training_seconds | 1.3828 | 178.3 | |
| cpu_seconds | 1.3594 | 147.36 | |
| batch_inference_seconds | 0.010504 | 1.5091 | |
| post_fit_rss_mib | 292.25 | 343.73 | |
| process_peak_mib | 385.5 | 477.68 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1592, 17], [15, 176]] to [[1596, 13], [6, 185]]. The neural model changes false positives by -4 and false negatives by -9.
Validation-selected thresholds are 0.675 and 0.875.

Held-out F1 improved (0.9167 to 0.9512). The neural fit took 128.9 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.950, 0.951 and 0.917. The corresponding neural scores are 0.922, 0.962 and 0.951. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F400` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
