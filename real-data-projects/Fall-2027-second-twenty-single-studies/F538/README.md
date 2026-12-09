# Ultrasound classification with fewer positive training examples

Hanqi Zhuang · F538

## Research connection

Reduce the positive class only in the training partition and keep validation and test intact. This examines class imbalance using ultrasound. The original study concerns dermoscopy and GAN augmentation.

Selected reference — [Tackling the class imbalanced dermoscopic image classification using data augmentation and GAN](https://doi.org/10.1007/s11042-023-17067-1)

Other papers listed in the tracker

- [Extraction and interpretation of EEG features for diagnosis and severity prediction of Alzheimer's Disease and Frontotemporal dementia using deep learning](https://doi.org/10.1016/j.bspc.2025.108667)
- [Exploration of the Relevance of MicroRNA Signatures for Cancer Detection and Multiclass Cancer Classification](https://doi.org/10.1109/ACCESS.2023.3280066)

## Dataset and split

[Public data source](https://medmnist.com/)

780 examples and 196 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 246 | 147 / 99 |
| validation | 78 | 21 / 57 |
| test | 156 | 42 / 114 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.86179 | 0.84444 | -2.01% |
| precision | 0.80303 | 0.73077 | -9.00% |
| recall | 0.92982 | 1 | +7.55% |
| accuracy | 0.78205 | 0.73077 | -6.56% |
| auroc | 0.79302 | 0.69089 | -12.88% |
| average_precision | 0.89812 | 0.83729 | -6.77% |
| brier | 0.19358 | 0.24893 | +28.59% |
| parameters | 197 | 1.2979e+05 | |
| training_seconds | 0.06132 | 19.271 | |
| cpu_seconds | 0.03125 | 4.8594 | |
| batch_inference_seconds | 0.00025718 | 0.045336 | |
| post_fit_rss_mib | 259.3 | 375.71 | |
| process_peak_mib | 267.95 | 376.17 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[16, 26], [8, 106]] to [[0, 42], [0, 114]]. The neural model changes false positives by +16 and false negatives by -8.
Validation-selected thresholds are 0.150 and 0.050.

Train, validation and test F1 for the baseline are 0.697, 0.893 and 0.862. The corresponding neural scores are 0.574, 0.844 and 0.844. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F538` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
