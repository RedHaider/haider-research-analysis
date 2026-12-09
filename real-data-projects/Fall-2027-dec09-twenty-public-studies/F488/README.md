# Recognition of an upward voice command using spectral frames

Shuochao Yao · F488

## Research connection

Time-frequency sensing work motivates spectral inputs. The test holds out speakers and compares two supervised models. No self-supervised pretraining was used.

Selected reference — [Contrastive Self-Supervised Representation Learning for Sensing Signals from the Time-Frequency Perspective](https://doi.org/10.1109/ICCCN52240.2021.9522151)

Other papers listed in the tracker

- [DeepSense: A Unified Deep Learning Framework for Time-Series Mobile Sensing Data Processing](https://doi.org/10.1145/3038912.3052577)
- [STFNets: Learning Sensing Signals from the Time-Frequency Perspective with Short-Time Fourier Neural Networks](https://doi.org/10.1145/3308558.3313426)

## Dataset and split

[Public data source](https://www.tensorflow.org/tutorials/audio/simple_audio)

4,400 examples and 320 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 2608 | 2301 / 307 |
| validation | 926 | 796 / 130 |
| test | 866 | 753 / 113 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.51408 | 0.69804 | +35.78% |
| precision | 0.4269 | 0.62676 | +46.82% |
| recall | 0.64602 | 0.78761 | +21.92% |
| accuracy | 0.84065 | 0.91109 | +8.38% |
| auroc | 0.84872 | 0.93607 | +10.29% |
| average_precision | 0.42573 | 0.75833 | +78.12% |
| brier | 0.13903 | 0.10213 | -26.55% |
| parameters | 321 | 1.2979e+05 | |
| training_seconds | 1.0522 | 42.829 | |
| cpu_seconds | 1.0156 | 35.406 | |
| batch_inference_seconds | 0.0027821 | 0.22652 | |
| post_fit_rss_mib | 282.24 | 411.16 | |
| process_peak_mib | 291.79 | 412.32 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[655, 98], [40, 73]] to [[700, 53], [24, 89]]. The neural model changes false positives by -45 and false negatives by -16.
Validation-selected thresholds are 0.600 and 0.650.

Train, validation and test F1 for the baseline are 0.572, 0.555 and 0.514. The corresponding neural scores are 0.631, 0.608 and 0.698. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F488` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
