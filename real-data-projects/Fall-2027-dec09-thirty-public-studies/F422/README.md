# Distinguish lying from other stationary postures

Kelly Caine · F422

## Research connection

The wearable computing paper motivates participant-disjoint sensing evaluation. The benchmark measures recognition rather than comfort or usability. Restrict each split to sitting, standing and lying. This forces the models to distinguish similar stationary states.

Selected reference — [Wearable computing: a human-centered view of key concepts, application domains, and quality factors](https://doi.org/10.1145/2628363.2645669)

Other papers listed in the tracker

- [Understanding the wearability of head-mounted devices from a human-centered perspective](https://doi.org/10.1145/2634317.2634340)
- [Transparency, Trust, and Security Needs for the Design of Digital News Authentication Tools](https://doi.org/10.1145/3579534)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

Use official test participants and hold out five training participants for validation. Both models use the released feature vectors, rather than raw sensor histories.

The prepared dataset contains 10,299 examples and 561 model inputs. The three partitions use 5,627 examples. The prepared matrix contained 462,013 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 3084 | 2011 / 1073 |
| validation | 983 | 649 / 334 |
| test | 1560 | 1023 / 537 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.9925 | 0.96154 | -3.12% |
| precision | 1 | 0.99404 | -0.60% |
| recall | 0.9851 | 0.9311 | -5.48% |
| accuracy | 0.99487 | 0.97436 | -2.06% |
| auroc | 0.99976 | 0.9903 | -0.95% |
| average_precision | 0.99957 | 0.98813 | -1.14% |
| brier | 0.01265 | 0.026101 | +106.33% |
| parameters | 562 | 2.9776e+05 | |
| training_seconds | 0.51456 | 9.155 | |
| cpu_seconds | 0.46875 | 7.2812 | |
| batch_inference_seconds | 0.0095974 | 0.043005 | |
| post_fit_rss_mib | 284.93 | 361.97 | |
| process_peak_mib | 405.5 | 405.5 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1023, 0], [8, 529]] to [[1020, 3], [37, 500]]. The neural model changes false positives by +3 and false negatives by +29.
Validation-selected thresholds are 0.100 and 0.050.

Held-out F1 declined (0.9925 to 0.9615). The neural fit took 17.8 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.991, 0.996 and 0.992. The corresponding neural scores are 1.000, 0.923 and 0.962. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F422` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
