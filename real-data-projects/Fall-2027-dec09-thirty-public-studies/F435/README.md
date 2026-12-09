# Predict high lighting demand from earlier measurements

Jacob Sorber · F435

## Research connection

Energy-aware sensing motivates forecasting demand peaks. Lighting signals provide an energy proxy without measuring intermittent hardware.

Selected reference — [Tula: Balancing Energy for Sensing and Communication in a Perpetual Mobile System](https://doi.org/10.1109/TMC.2012.52)

Other papers listed in the tracker

- [Time-sensitive Intermittent Computing Meets Legacy Software](https://doi.org/10.1145/3373376.3378476)
- [The Future of Sensing is Batteryless, Intermittent, and Awesome](https://doi.org/10.1145/3131672.3131699)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)

Use 24 preceding readings and forecast the upper-tail event in the following reading. Derive the cutoff from training values, and use purged chronological splits.

The prepared dataset contains 19,711 examples and 24 model inputs. The three partitions use 19,661 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 11998 | 11447 / 551 |
| validation | 3720 | 3686 / 34 |
| test | 3943 | 3902 / 41 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.10219 | 0.26943 | +163.66% |
| precision | 0.072917 | 0.17105 | +134.59% |
| recall | 0.17073 | 0.63415 | +271.43% |
| accuracy | 0.96881 | 0.96424 | -0.47% |
| auroc | 0.93925 | 0.91047 | -3.06% |
| average_precision | 0.10969 | 0.16282 | +48.44% |
| brier | 0.043971 | 0.039406 | -10.38% |
| parameters | 25 | 3.2624e+05 | |
| training_seconds | 0.14745 | 32.536 | |
| cpu_seconds | 0.14062 | 30.828 | |
| batch_inference_seconds | 0.0021436 | 0.20908 | |
| post_fit_rss_mib | 270.82 | 353.32 | |
| process_peak_mib | 292.02 | 356.7 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[3813, 89], [34, 7]] to [[3776, 126], [15, 26]]. The neural model changes false positives by +37 and false negatives by -19.
Validation-selected thresholds are 0.875 and 0.775.

Held-out F1 improved (0.1022 to 0.2694). The neural fit took 220.7 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.378, 0.327 and 0.102. The corresponding neural scores are 0.556, 0.291 and 0.269. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F435` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.2759 for the tree and 0.2694 for the neural model.
