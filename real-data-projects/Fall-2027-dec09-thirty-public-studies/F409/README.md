# Next-hour bike demand under a chronological split

Suining He · F409

## Research connection

The bike-expansion paper motivates demand modeling as a planning input. This uses aggregate rentals and cannot recommend station locations.

Selected reference — [Equity-Aware Cross-Graph Interactive Reinforcement Learning for Bike Station Network Expansion](https://doi.org/10.1145/3589132.3625588)

Other papers listed in the tracker

- [Cross-Modality Graph-based Language and Sensor Data Co-Learning of Human-Mobility Interaction](https://doi.org/10.1145/3610904)
- [Driver Maneuver Identification with Multi-Representation Learning and Meta Model Update Designs](https://doi.org/10.1145/3534603)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

Use preceding-hour weather and the next hour's known calendar. Drop pairs separated by missing hours. Use a chronological split with 24-example gaps. Counts are rentals per hour.

The prepared dataset contains 17,303 examples and 11 model inputs. The three partitions use 17,255 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 10530 | Continuous target |
| validation | 3264 | Continuous target |
| test | 3461 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 144.1 | 91.322 | -36.62% |
| rmse | 209.69 | 131.21 | -37.43% |
| r2 | 0.093114 | 0.64495 | +592.64% |
| parameters | 12 | 2.0976e+05 | |
| training_seconds | 0.02344 | 13.204 | |
| cpu_seconds | 0.015625 | 11.672 | |
| batch_inference_seconds | 0.00014962 | 0.060444 | |
| post_fit_rss_mib | 266.26 | 339.3 | |
| process_peak_mib | 274.38 | 340.7 | |

Held-out RMSE improved (209.6917 to 131.2053). The neural fit took 563.3 times the baseline fit time.

Train, validation and test RMSE for the baseline are 114.007, 199.464 and 209.692. The corresponding neural scores are 56.163, 105.936 and 131.205. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F409` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out RMSE was 133.4117 for the tree and 131.2053 for the neural model.
