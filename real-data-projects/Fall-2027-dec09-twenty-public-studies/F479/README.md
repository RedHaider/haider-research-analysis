# Detection of elevated appliance demand from past readings

Abdullah Mueen · F479

## Research connection

DAMP motivates time-series anomaly detection. Use the next observed demand crossing a train-derived upper decile as a labeled spike, with ordered train, validation and test windows. This evaluates supervised event forecasting rather than streaming discord discovery.

Selected reference — [DAMP: accurate time series anomaly detection on trillions of datapoints and ultra-fast arriving data streams](https://doi.org/10.1007/s10618-022-00911-7)

Other papers listed in the tracker

- [Matrix Profile XXIV: Scaling Time Series Anomaly Detection to Trillions of Datapoints and Ultra-fast Arriving Data Streams](https://doi.org/10.1145/3534678.3539271)
- [Experimental Comparison and Survey of Twelve Time Series Anomaly Detection Algorithms (Extended Abstract)](https://doi.org/10.24963/ijcai.2022/801)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)

19,711 examples and 24 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 11998 | 10831 / 1167 |
| validation | 3720 | 3359 / 361 |
| test | 3943 | 3634 / 309 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.68889 | 0.71586 | +3.91% |
| precision | 0.67601 | 0.69512 | +2.83% |
| recall | 0.70227 | 0.73786 | +5.07% |
| accuracy | 0.95029 | 0.9541 | +0.40% |
| auroc | 0.93424 | 0.94137 | +0.76% |
| average_precision | 0.69813 | 0.74398 | +6.57% |
| brier | 0.079601 | 0.082409 | +3.53% |
| parameters | 25 | 3.2624e+05 | |
| training_seconds | 0.11893 | 49.66 | |
| cpu_seconds | 0.10938 | 23.047 | |
| batch_inference_seconds | 0.00053482 | 0.19691 | |
| post_fit_rss_mib | 271.17 | 353.54 | |
| process_peak_mib | 292.27 | 356.95 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[3530, 104], [92, 217]] to [[3534, 100], [81, 228]]. The neural model changes false positives by -4 and false negatives by -11.
Validation-selected thresholds are 0.775 and 0.850.

Train, validation and test F1 for the baseline are 0.691, 0.741 and 0.689. The corresponding neural scores are 0.738, 0.764 and 0.716. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F479` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.7152 for the tree and 0.7159 for the neural model.
