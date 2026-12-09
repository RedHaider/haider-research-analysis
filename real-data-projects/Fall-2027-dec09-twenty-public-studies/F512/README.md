# Gesture prediction from surface EMG on unseen people

Ramana Vinjamuri · F512

## Research connection

The rehabilitation paper motivates movement-related signal modeling. Test a real EMG gesture class with disjoint people. Rehabilitation efficacy and haptic control are outside the benchmark.

Selected reference — [Adaptive Learning-Based Haptic Motion Copying for Stroke Rehabilitation Using Gaussian Process Regression](https://doi.org/10.1109/i-CREATe67590.2025.11478159)

Other papers listed in the tracker

- [Facial Expression Recognition With an Efficient Mix Transformer for Affective Human-Robot Interaction](https://doi.org/10.1109/TAFFC.2025.3567966)
- [A Hybrid EEG-EMG Framework for Humanoid Control using Deep Learning Transformers](https://doi.org/10.1109/ROBIO64047.2024.10907308)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/481/emg+data+for+gestures)

22,791 examples and 64 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 14067 | 11725 / 2342 |
| validation | 3646 | 3060 / 586 |
| test | 5078 | 4242 / 836 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.5977 | 0.69395 | +16.10% |
| precision | 0.5133 | 0.65295 | +27.21% |
| recall | 0.71531 | 0.74043 | +3.51% |
| accuracy | 0.84147 | 0.89248 | +6.06% |
| auroc | 0.85644 | 0.91623 | +6.98% |
| average_precision | 0.57557 | 0.72759 | +26.41% |
| brier | 0.14562 | 0.10706 | -26.48% |
| parameters | 65 | 2.1824e+05 | |
| training_seconds | 0.24233 | 27.175 | |
| cpu_seconds | 0.25 | 25.188 | |
| batch_inference_seconds | 0.003373 | 0.12085 | |
| post_fit_rss_mib | 276.56 | 346.97 | |
| process_peak_mib | 319.32 | 350.64 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[3675, 567], [238, 598]] to [[3913, 329], [217, 619]]. The neural model changes false positives by -238 and false negatives by -21.
Validation-selected thresholds are 0.550 and 0.850.

Train, validation and test F1 for the baseline are 0.687, 0.591 and 0.598. The corresponding neural scores are 0.871, 0.682 and 0.694. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F512` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
