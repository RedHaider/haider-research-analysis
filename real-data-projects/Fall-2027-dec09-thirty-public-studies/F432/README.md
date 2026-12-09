# Recognize ST–T findings from limb-lead morphology

Feng Luo · F432

## Research connection

The EHR representation paper motivates structured clinical prediction across patients. This uses ECG measurements from one exam and cannot model longitudinal EHR records. Restrict predictors to measurements from the six limb leads. This tests a narrower clinical input set, with separate patients per split.

Selected reference — [MHGRL: An Effective Representation Learning Model for Electronic Health Records](https://aclanthology.org/2024.lrec-main.985)

Other papers listed in the tracker

- [Interpretable machine learning based decision-making system for lung adenocarcinoma metastasis: a population-based study with exploration of multi-classification models](https://doi.org/10.1186/s12911-026-03341-3)
- [A Large-Scale Dataset for Molecular Structure-Language Description via a Rule-Regularized Method](https://doi.org/10.48550/arXiv.2602.02320)

## Dataset and split

[Public data source](https://physionet.org/content/ptb-xl/1.0.3/)

Use PTB-XL patient-disjoint folds 1–8, 9 and 10. Features are precomputed ECG measurements and labels are recorded ECG findings. Performance does not establish clinical utility.

The prepared dataset contains 21,799 examples and 378 model inputs. The three partitions use 21,799 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 17418 | 12880 / 4538 |
| validation | 2183 | 1607 / 576 |
| test | 2198 | 1623 / 575 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.70982 | 0.73143 | +3.04% |
| precision | 0.62029 | 0.68923 | +11.11% |
| recall | 0.82957 | 0.77913 | -6.08% |
| accuracy | 0.82257 | 0.85032 | +3.37% |
| auroc | 0.89798 | 0.9089 | +1.22% |
| average_precision | 0.74713 | 0.78608 | +5.21% |
| brier | 0.12427 | 0.11719 | -5.70% |
| parameters | 379 | 2.6848e+05 | |
| training_seconds | 14.435 | 21.303 | |
| cpu_seconds | 13.688 | 19.047 | |
| batch_inference_seconds | 0.012719 | 0.062047 | |
| post_fit_rss_mib | 258 | 322.68 | |
| process_peak_mib | 737.45 | 737.45 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1331, 292], [98, 477]] to [[1421, 202], [127, 448]]. The neural model changes false positives by -90 and false negatives by +29.
Validation-selected thresholds are 0.475 and 0.600.

Held-out F1 improved (0.7098 to 0.7314). The neural fit took 1.5 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.718, 0.697 and 0.710. The corresponding neural scores are 0.751, 0.715 and 0.731. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F432` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

ECG predictors are precomputed measurements linked by ECG identifier. The reference feature release is [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/). Clinical generalization and calibration require separate evaluation.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.7297 for the tree and 0.7314 for the neural model.
