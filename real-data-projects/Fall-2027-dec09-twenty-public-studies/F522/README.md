# Sensor recognition under time-ordered acquisition shift

Jian Huang · F522

## Research connection

The industrial wireless prediction paper motivates evaluation under temporal change. The public gas sensor label is a measurement-stream proxy. No wireless channels are estimated.

Selected reference — [Learning to Predict: Collaborative Cloud-Edge Multi-Time-Scale Attention Model for Industrial Wireless Channel Prediction](https://doi.org/10.1109/TCCN.2025.3584880)

Other papers listed in the tracker

- [Adaptive cooperation in large-scale MARL via dynamic grouping and cooperation switching](https://doi.org/10.1016/j.eswa.2026.132180)
- [Enhancing doctor-patient communication using large language models for pathology report interpretation](https://doi.org/10.1186/s12911-024-02838-z)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset)

13,910 examples and 128 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5933 | 5449 / 484 |
| validation | 3907 | 3130 / 777 |
| test | 4070 | 3395 / 675 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.040868 | 0.36831 | +801.21% |
| precision | 0.14815 | 0.34686 | +134.13% |
| recall | 0.023704 | 0.39259 | +1556.25% |
| accuracy | 0.81548 | 0.77666 | -4.76% |
| auroc | 0.72015 | 0.80444 | +11.70% |
| average_precision | 0.25058 | 0.38192 | +52.42% |
| brier | 0.16918 | 0.1469 | -13.17% |
| parameters | 129 | 2.2848e+05 | |
| training_seconds | 0.69605 | 9.2712 | |
| cpu_seconds | 0.6875 | 8.0156 | |
| batch_inference_seconds | 0.0054159 | 0.092367 | |
| post_fit_rss_mib | 274.78 | 345.9 | |
| process_peak_mib | 309.58 | 347.93 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[3303, 92], [659, 16]] to [[2896, 499], [410, 265]]. The neural model changes false positives by +407 and false negatives by -249.
Validation-selected thresholds are 0.100 and 0.050.

Train, validation and test F1 for the baseline are 0.924, 0.636 and 0.041. The corresponding neural scores are 0.799, 0.542 and 0.368. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F522` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.2790 for the tree and 0.3683 for the neural model.
