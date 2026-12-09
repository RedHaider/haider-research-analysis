# Breast ultrasound classification with a missing image region

Zhaozheng Yin · F557

## Research connection

Zero a fixed central region for all partitions and compare a spatial network against a linear baseline. This is image classification and does not reproduce segmentation or domain adaptation.

Selected reference — [Pseudo-Label Guided Contrastive Learning for Semi-Supervised Medical Image Segmentation](https://doi.org/10.1109/CVPR52729.2023.01895)

Other papers listed in the tracker

- [Semi-supervised Domain Adaptive Medical Image Segmentation Through Consistency Regularized Disentangled Contrastive Learning](https://doi.org/10.1007/978-3-031-43901-8_25)
- [MVCM: Enhancing Multi-View and Cross-Modality Alignment for Medical Visual Question Answering and Medical Image-Text Retrieval](https://openaccess.thecvf.com/content/CVPR2025W/MULA2025/html/Zou_MVCM_Enhancing_Multi-View_and_Cross-Modality_Alignment_for_Medical_Visual_Question_CVPRW_2025_paper.html)

## Dataset and split

[Public data source](https://medmnist.com/)

780 examples and 784 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 546 | 147 / 399 |
| validation | 78 | 21 / 57 |
| test | 156 | 42 / 114 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.84677 | 0.85393 | +0.85% |
| precision | 0.78358 | 0.7451 | -4.91% |
| recall | 0.92105 | 1 | +8.57% |
| accuracy | 0.75641 | 0.75 | -0.85% |
| auroc | 0.80347 | 0.75042 | -6.60% |
| average_precision | 0.90446 | 0.85232 | -5.76% |
| brier | 0.16696 | 0.215 | +28.77% |
| parameters | 785 | 1.2979e+05 | |
| training_seconds | 0.32879 | 23.113 | |
| cpu_seconds | 0.29688 | 17.469 | |
| batch_inference_seconds | 0.00083112 | 0.15692 | |
| post_fit_rss_mib | 260.56 | 405.43 | |
| process_peak_mib | 268.77 | 426.55 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[13, 29], [9, 105]] to [[3, 39], [0, 114]]. The neural model changes false positives by +10 and false negatives by -9.
Validation-selected thresholds are 0.175 and 0.200.

Train, validation and test F1 for the baseline are 0.944, 0.902 and 0.847. The corresponding neural scores are 0.850, 0.868 and 0.854. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F557` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
