# Ultrasound image classification with occlusion and noise

Damla Turgut · F703

## Research connection

The paper studies medical segmentation with uncertainty. The experiment tests binary recognition and probability quality after a fixed image perturbation. It does not measure organ contours or clinical uncertainty.

Selected reference — [Self-Supervised Learning for Organs At Risk and Tumor Segmentation with Uncertainty Quantification](https://doi.org/10.48550/arXiv.2305.02491)

Other papers listed in the tracker

- [Animal monitoring with unmanned aerial vehicle-aided wireless sensor networks](https://doi.org/10.1109/LCN.2015.7366291)
- [Routing towards a mobile sink using virtual coordinates in a wireless sensor network](https://doi.org/10.1109/ICC.2014.6883287)

## Dataset and split

[Public data source](https://medmnist.com/)

780 examples and 196 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 546 | 147 / 399 |
| validation | 78 | 21 / 57 |
| test | 156 | 42 / 114 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.72464 | 0.84758 | +16.97% |
| precision | 0.80645 | 0.73548 | -8.80% |
| recall | 0.65789 | 1 | +52.00% |
| accuracy | 0.63462 | 0.73718 | +16.16% |
| auroc | 0.68421 | 0.75689 | +10.62% |
| average_precision | 0.84962 | 0.85862 | +1.06% |
| brier | 0.30354 | 0.1988 | -34.50% |
| parameters | 197 | 1.2979e+05 | |
| training_seconds | 0.034793 | 6.101 | |
| cpu_seconds | 0.03125 | 5.3594 | |
| batch_inference_seconds | 0.00015252 | 0.032101 | |
| post_fit_rss_mib | 260.08 | 376.29 | |
| process_peak_mib | 268.01 | 376.56 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[24, 18], [39, 75]] to [[1, 41], [0, 114]]. The neural model changes false positives by +23 and false negatives by -39.
Validation-selected thresholds are 0.275 and 0.200.

Train, validation and test F1 for the baseline are 0.918, 0.900 and 0.725. The corresponding neural scores are 0.854, 0.891 and 0.848. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F703` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
