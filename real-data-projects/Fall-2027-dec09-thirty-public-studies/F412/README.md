# Gas identification from steady-state features during sensor aging

Dongjin Song · F412

## Research connection

The time-series classification paper motivates stable recognition under data shift. The benchmark uses extracted sensor-response features in ordered batches. Use the first two steady-state summary measurements per sensor. The experiment tests whether compact sensor descriptors survive chronological drift.

Selected reference — [Rank Supervised Contrastive Learning for Time Series Classification](https://doi.org/10.1109/ICDM59182.2024.00102)

Other papers listed in the tracker

- [The 11th Mining and Learning from Time Series (MILETS): From Classical Methods to LLMs](https://doi.org/10.1145/3711896.3737867)
- [The 10th Mining and Learning from Time Series Workshop: From Classical Methods to LLMs](https://doi.org/10.1145/3637528.3671489)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset)

Train on batches 1–6, validate on batches 7–8 and test on batches 9–10. Later batches can differ in both sensor behavior and label prevalence.

The prepared dataset contains 13,910 examples and 32 model inputs. The three partitions use 13,910 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5933 | 4375 / 1558 |
| validation | 3907 | 3134 / 773 |
| test | 4070 | 3392 / 678 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.085784 | 0.40785 | +375.44% |
| precision | 0.25362 | 0.78243 | +208.50% |
| recall | 0.051622 | 0.27581 | +434.29% |
| accuracy | 0.81671 | 0.86658 | +6.11% |
| auroc | 0.46913 | 0.78572 | +67.48% |
| average_precision | 0.19789 | 0.51512 | +160.31% |
| brier | 0.162 | 0.13957 | -13.84% |
| parameters | 33 | 2.1312e+05 | |
| training_seconds | 0.1494 | 12.303 | |
| cpu_seconds | 0.15625 | 10.203 | |
| batch_inference_seconds | 0.0007663 | 0.096553 | |
| post_fit_rss_mib | 269.77 | 340.05 | |
| process_peak_mib | 309.49 | 340.59 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[3289, 103], [643, 35]] to [[3340, 52], [491, 187]]. The neural model changes false positives by -51 and false negatives by -152.
Validation-selected thresholds are 0.275 and 0.750.

Held-out F1 improved (0.0858 to 0.4079). The neural fit took 82.4 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.982, 0.916 and 0.086. The corresponding neural scores are 0.973, 0.773 and 0.408. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F412` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.8118 for the tree and 0.4079 for the neural model.
