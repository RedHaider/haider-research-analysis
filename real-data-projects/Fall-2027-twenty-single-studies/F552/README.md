# Text classification under length shift

Shiqi Zhang · F552

## Research connection

The length-ordered split compares text classifiers on messages outside the training length range. No reinforcement learning or LLM inference is involved.

Selected reference — [GTA: Supervised-Guided Reinforcement Learning for Text Classification with Large Language Models](https://aclanthology.org/2025.findings-emnlp.56/)

Other papers listed in the tracker

- [HABIT: Chrono-Synergia Robust Progressive Learning Framework for Composed Image Retrieval](https://doi.org/10.1609/aaai.v40i8.37608)
- [Hybrid Disagreement-Diversity Active Learning for Bioacoustic Sound Event Detection](https://ieeexplore.ieee.org/document/11226784)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

5,159 examples and 1,536 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 3095 | 3025 / 70 |
| validation | 774 | 651 / 123 |
| test | 1290 | 841 / 449 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.90307 | 0.7606 | -15.78% |
| precision | 0.96222 | 0.98582 | +2.45% |
| recall | 0.85078 | 0.61915 | -27.23% |
| accuracy | 0.93643 | 0.86434 | -7.70% |
| auroc | 0.97454 | 0.95742 | -1.76% |
| average_precision | 0.96485 | 0.94533 | -2.02% |
| brier | 0.057393 | 0.14114 | +145.91% |
| parameters | 1537 | 4.5376e+05 | |
| training_seconds | 0.59053 | 17.774 | |
| cpu_seconds | 0.57812 | 6.2188 | |
| batch_inference_seconds | 0.015687 | 0.050605 | |
| post_fit_rss_mib | 283.41 | 355.03 | |
| process_peak_mib | 394.98 | 394.98 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[826, 15], [67, 382]] to [[837, 4], [171, 278]]. The neural model changes false positives by -11 and false negatives by +104.
Validation-selected thresholds are 0.400 and 0.100.

Train, validation and test F1 for the baseline are 0.940, 0.855 and 0.903. The corresponding neural scores are 0.420, 0.846 and 0.761. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F552` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
