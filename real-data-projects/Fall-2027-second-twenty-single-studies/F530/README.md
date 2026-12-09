# Clinical signal classification under a held-out patient split

Sha Lai · F530

## Research connection

The source compares models for aphasia recovery. This study borrows its clinical prediction setup using public ECG morphology measurements and a positive target defined from a prespecified set of ST/T-related diagnostic codes. It does not predict stroke or language recovery.

Selected reference — [An Exploration of Machine Learning Methods for Predicting Post-stroke Aphasia Recovery](https://doi.org/10.1145/3453892.3461319)

Other papers listed in the tracker

- [A machine learning approach for predicting post-stroke aphasia recovery: a pilot study](https://doi.org/10.1145/3389189.3389204)
- [Fusion Approaches to Predict Post-stroke Aphasia Severity from Multimodal Neuroimaging Data](https://doi.org/10.1109/ICCVW60793.2023.00279)

## Dataset and split

[Public data source](https://physionet.org/content/ptb-xl/1.0.3/)

21,799 examples and 782 model inputs. The experiment contained 11,690 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 17418 | 12880 / 4538 |
| validation | 2183 | 1607 / 576 |
| test | 2198 | 1623 / 575 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.74979 | 0.749 | -0.11% |
| precision | 0.71384 | 0.69118 | -3.17% |
| recall | 0.78957 | 0.81739 | +3.52% |
| accuracy | 0.86215 | 0.85669 | -0.63% |
| auroc | 0.91667 | 0.92874 | +1.32% |
| average_precision | 0.79248 | 0.84033 | +6.04% |
| brier | 0.1095 | 0.11115 | +1.50% |
| parameters | 783 | 3.3312e+05 | |
| training_seconds | 24.622 | 25.79 | |
| cpu_seconds | 24.5 | 23.297 | |
| batch_inference_seconds | 0.024059 | 0.061671 | |
| post_fit_rss_mib | 120.02 | 285.73 | |
| process_peak_mib | 557.41 | 557.41 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1441, 182], [121, 454]] to [[1413, 210], [105, 470]]. The neural model changes false positives by +28 and false negatives by -16.
Validation-selected thresholds are 0.550 and 0.600.

Train, validation and test F1 for the baseline are 0.773, 0.741 and 0.750. The corresponding neural scores are 0.815, 0.768 and 0.749. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F530` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

ECG predictors are precomputed measurements linked by ECG identifier. The reference feature release is [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/). Clinical generalization and calibration require separate evaluation.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.7847 for the tree and 0.7490 for the neural model.
