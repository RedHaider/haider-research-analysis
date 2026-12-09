# Ultrasound classification under count noise

Yufei Tang · F536

## Research connection

The paper studies CT noise and domain adaptation. Use a Poisson-like noise perturbation on held-out public breast ultrasound images as a modality proxy. It is not CT dose modeling.

Selected reference — [Low-Dose CT Image Synthesis for Domain Adaptation Imaging Using a Generative Adversarial Network With Noise Encoding Transfer Learning](https://doi.org/10.1109/TMI.2023.3261822)

Other papers listed in the tracker

- [Physics-informed machine learning for advancing computational medical imaging: integrating data-driven approaches with fundamental physical principles](https://doi.org/10.1007/s10462-025-11303-w)
- [Reliable machine prognostic health management in the presence of missing data](https://doi.org/10.1002/cpe.5762)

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
| f1 | 0.75893 | 0.85393 | +12.52% |
| precision | 0.77273 | 0.7451 | -3.58% |
| recall | 0.74561 | 1 | +34.12% |
| accuracy | 0.65385 | 0.75 | +14.71% |
| auroc | 0.63116 | 0.76546 | +21.28% |
| average_precision | 0.82089 | 0.85798 | +4.52% |
| brier | 0.30503 | 0.19113 | -37.34% |
| parameters | 197 | 1.2979e+05 | |
| training_seconds | 0.10326 | 26.873 | |
| cpu_seconds | 0.078125 | 8.4062 | |
| batch_inference_seconds | 0.00042572 | 0.036163 | |
| post_fit_rss_mib | 260.81 | 375.56 | |
| process_peak_mib | 268.63 | 376.04 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[17, 25], [29, 85]] to [[3, 39], [0, 114]]. The neural model changes false positives by +14 and false negatives by -29.
Validation-selected thresholds are 0.275 and 0.200.

Train, validation and test F1 for the baseline are 0.918, 0.900 and 0.759. The corresponding neural scores are 0.854, 0.891 and 0.854. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F536` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
