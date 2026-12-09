# Predict recorded heart rate from selected ECG morphology

Mimi Xie · F501

## Research connection

The cited study estimates heart-rate variability. Predict the recorded heart-rate feature using patient-disjoint PTB-XL folds. Exclude global rate, interval and timing fields by using only lead-specific wave-area features. The target is heart rate rather than beat-to-beat variability.

Selected reference — [Efficient and Direct Inference of Heart Rate Variability using Both Signal Processing and Machine Learning](https://doi.org/10.1145/3580252.3586971)

Other papers listed in the tracker

- [Deep Learning Based IoT System for Real-time Traffic Risk Notifications](https://doi.org/10.1109/ISQED60706.2024.10528772)
- [Autonomous UAV-Assisted IoT Systems with Deep Reinforcement Learning Based Data Ferry](https://doi.org/10.23919/DATE64628.2025.10993262)

## Dataset and split

[Public data source](https://physionet.org/content/ptb-xl-plus/1.0.1/)

21,799 examples and 120 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 17418 | Continuous target |
| validation | 2183 | Continuous target |
| test | 2198 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 11.776 | 10.824 | -8.08% |
| rmse | 16.099 | 14.837 | -7.84% |
| r2 | 0.15652 | 0.28357 | +81.17% |
| parameters | 121 | 2.272e+05 | |
| training_seconds | 0.097269 | 22.22 | |
| cpu_seconds | 0.09375 | 20.172 | |
| batch_inference_seconds | 0.0031968 | 0.046744 | |
| post_fit_rss_mib | 415.48 | 474.5 | |
| process_peak_mib | 799 | 799 | |

Train, validation and test RMSE for the baseline are 15.488, 15.915 and 16.099. The corresponding neural scores are 13.480, 14.692 and 14.837. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F501` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

ECG predictors are precomputed measurements linked by ECG identifier. The reference feature release is [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/). Clinical generalization and calibration require separate evaluation.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out RMSE was 14.9374 for the tree and 14.8368 for the neural model.
