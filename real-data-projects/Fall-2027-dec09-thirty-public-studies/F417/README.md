# Recognize standing using gyroscope features alone

Guoquan Huang · F417

## Research connection

The proprioceptive state estimation paper motivates prediction from body-motion measurements. The wearable benchmark has class labels and cannot estimate robot position. Restrict the wearable inputs to gyroscope features, with separate participants for validation and test.

Selected reference — [Proprioceptive-only State Estimation for Legged Robots with Set-Coverage Measurements of Learned Dynamics](https://doi.org/10.48550/arXiv.2603.18308)

Other papers listed in the tracker

- [GeoVINS: Geographic-Visual-Inertial Navigation System for Large-Scale Drift-Free Aerial State Estimation](https://doi.org/10.1109/TRO.2025.3613467)
- [Symmetry and Uncertainty-Aware Object SLAM for 6DoF Object Pose Estimation](https://doi.org/10.1109/CVPR52688.2022.01448)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

Use official test participants and hold out five training participants for validation. Both models use the released feature vectors, rather than raw sensor histories.

The prepared dataset contains 10,299 examples and 213 model inputs. The three partitions use 10,299 examples. The prepared matrix contained 175,269 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5692 | 4599 / 1093 |
| validation | 1660 | 1379 / 281 |
| test | 2947 | 2415 / 532 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.69732 | 0.75888 | +8.83% |
| precision | 0.71094 | 0.75465 | +6.15% |
| recall | 0.68421 | 0.76316 | +11.54% |
| accuracy | 0.89277 | 0.91245 | +2.20% |
| auroc | 0.94902 | 0.95353 | +0.47% |
| average_precision | 0.79532 | 0.84045 | +5.67% |
| brier | 0.091669 | 0.10046 | +9.59% |
| parameters | 214 | 2.4208e+05 | |
| training_seconds | 1.378 | 13.748 | |
| cpu_seconds | 1.1875 | 11.812 | |
| batch_inference_seconds | 0.0076249 | 0.0856 | |
| post_fit_rss_mib | 271.2 | 346.27 | |
| process_peak_mib | 405.37 | 405.37 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[2267, 148], [168, 364]] to [[2283, 132], [126, 406]]. The neural model changes false positives by -16 and false negatives by -42.
Validation-selected thresholds are 0.775 and 0.900.

Held-out F1 improved (0.6973 to 0.7589). The neural fit took 10.0 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.736, 0.765 and 0.697. The corresponding neural scores are 0.868, 0.819 and 0.759. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F417` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
