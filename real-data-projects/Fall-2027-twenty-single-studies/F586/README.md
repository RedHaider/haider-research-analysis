# Forecasting the near-term mean of indoor humidity

Tamara Sumner · F586

## Research connection

Use a chronological split and an embargo between overlapping windows. The public environmental series is a sensor-data proxy. No student learning or visualization study was conducted.

Selected reference — [Opening the Black Box: Investigating Student Understanding of Data Displays Using Programmable Sensor Technology](https://doi.org/10.1145/3372782.3406268)

Other papers listed in the tracker

- [Researchers and Practitioners Co-Designing for Expansive Science Learning and Educational Equity](https://repository.isls.org/handle/1/383)
- [HugBot: A soft robot designed to give human-like hugs](https://doi.org/10.1145/3311927.3325332)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)

19,706 examples and 24 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 12187 | Continuous target |
| validation | 3517 | Continuous target |
| test | 3942 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 1.6923 | 2.6155 | +54.55% |
| rmse | 3.0385 | 3.7117 | +22.16% |
| r2 | 0.97625 | 0.96455 | -1.20% |
| parameters | 25 | 3.2624e+05 | |
| training_seconds | 0.044764 | 22.321 | |
| cpu_seconds | 0.03125 | 18.609 | |
| batch_inference_seconds | 0.0003192 | 0.16177 | |
| post_fit_rss_mib | 267.29 | 352.84 | |
| process_peak_mib | 288.35 | 352.85 | |

Train, validation and test RMSE for the baseline are 2.200, 4.095 and 3.038. The corresponding neural scores are 2.334, 4.287 and 3.712. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F586` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
