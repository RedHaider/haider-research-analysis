# Two-hour outdoor temperature forecasting

Hongfeng Yu · F448

## Research connection

The remote-sensing paper motivates spatiotemporal forecasting. This experiment forecasts one outdoor sensor and has no satellite imagery.

Selected reference — [Ringmo-SenseV2: Remote Sensing Foundation Model for Spatiotemporal Prediction Based on Multisource Heterogeneous Time-Series Data](https://doi.org/10.1109/TGRS.2025.3565203)

Other papers listed in the tracker

- [Uncertainty Analysis and Visualization for Nitrogen Leaching with the Maize-N Model](https://doi.org/10.1109/BigData50022.2020.9378105)
- [Text-Image Matching for Cross-Modal Remote Sensing Image Retrieval via Graph Neural Network](https://doi.org/10.1109/JSTARS.2022.3231851)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)

Use 24 preceding readings to forecast the mean over the target window. Split chronologically with gaps to avoid shared raw readings across partitions.

The prepared dataset contains 19,700 examples and 24 model inputs. The three partitions use 19,628 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 11981 | Continuous target |
| validation | 3707 | Continuous target |
| test | 3940 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 0.79572 | 0.786 | -1.22% |
| rmse | 1.1795 | 1.171 | -0.72% |
| r2 | 0.9599 | 0.96048 | +0.06% |
| parameters | 25 | 3.2624e+05 | |
| training_seconds | 0.017324 | 36.319 | |
| cpu_seconds | 0.015625 | 34.016 | |
| batch_inference_seconds | 0.00052668 | 0.21163 | |
| post_fit_rss_mib | 270.52 | 353.61 | |
| process_peak_mib | 291.61 | 357 | |

Held-out RMSE improved (1.1795 to 1.1710). The neural fit took 2096.4 times the baseline fit time.

Train, validation and test RMSE for the baseline are 0.630, 0.998 and 1.179. The corresponding neural scores are 0.634, 0.976 and 1.171. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F448` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out RMSE was 2.6436 for the tree and 1.1710 for the neural model.
