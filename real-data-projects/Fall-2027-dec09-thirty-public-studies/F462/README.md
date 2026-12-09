# Recover recorded atrial fibrillation from ECG timing descriptors

Sina Khanmohammadi · F462

## Research connection

Medical data discretization motivates prediction from structured features. This tests ECG morphology with a common split and does not reproduce rule mining. Use waveform timing descriptors and exclude explicit heart rate and amplitude measurements. Evaluation holds out patients.

Selected reference — [A Gaussian mixture model based discretization algorithm for associative classification of medical data](https://doi.org/10.1016/j.eswa.2016.03.046)

Other papers listed in the tracker

- [SINDyG: sparse identification of nonlinear dynamical systems from graph-structured data, with applications to Stuart-Landau oscillator networks](https://doi.org/10.1093/comnet/cnaf029)
- [MSGCN: Multiplex Spatial Graph Convolution Network for Interlayer Link Weight Prediction](https://doi.org/10.48550/arXiv.2504.17749)

## Dataset and split

[Public data source](https://physionet.org/content/ptb-xl/1.0.3/)

Use PTB-XL patient-disjoint folds 1–8, 9 and 10. Features are precomputed ECG measurements and labels are recorded ECG findings. Performance does not establish clinical utility.

The prepared dataset contains 21,799 examples and 108 model inputs. The three partitions use 21,799 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 17418 | 16207 / 1211 |
| validation | 2183 | 2032 / 151 |
| test | 2198 | 2046 / 152 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.80826 | 0.8 | -1.02% |
| precision | 0.73262 | 0.7234 | -1.26% |
| recall | 0.90132 | 0.89474 | -0.73% |
| accuracy | 0.97043 | 0.96906 | -0.14% |
| auroc | 0.95818 | 0.95888 | +0.07% |
| average_precision | 0.71016 | 0.77041 | +8.48% |
| brier | 0.036236 | 0.042231 | +16.55% |
| parameters | 109 | 2.2528e+05 | |
| training_seconds | 0.69056 | 20.742 | |
| cpu_seconds | 0.64062 | 19.281 | |
| batch_inference_seconds | 0.0042193 | 0.036449 | |
| post_fit_rss_mib | 289.02 | 348.8 | |
| process_peak_mib | 799.8 | 799.8 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1996, 50], [15, 137]] to [[1994, 52], [16, 136]]. The neural model changes false positives by +2 and false negatives by +1.
Validation-selected thresholds are 0.850 and 0.950.

Held-out F1 declined (0.8083 to 0.8000). The neural fit took 30.0 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.828, 0.802 and 0.808. The corresponding neural scores are 0.820, 0.799 and 0.800. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F462` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

ECG predictors are precomputed measurements linked by ECG identifier. The reference feature release is [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/). Clinical generalization and calibration require separate evaluation.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.8263 for the tree and 0.8000 for the neural model.
