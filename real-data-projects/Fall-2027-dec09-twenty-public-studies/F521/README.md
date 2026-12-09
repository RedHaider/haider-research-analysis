# Ultrasound recognition under test-only image noise

Mohamed Akrout · F521

## Research connection

The selected paper motivates an image robustness comparison. Use the official BreastMNIST split with noise applied to the test images. Skin lesions, diffusion augmentation and clinical validity are outside scope.

Selected reference — [Diffusion-Based Data Augmentation for Skin Disease Classification: Impact Across Original Medical Datasets to Fully Synthetic Images](https://doi.org/10.1007/978-3-031-53767-7_10)

Other papers listed in the tracker

- [Improving Skin Condition Classification with a Visual Symptom Checker Trained Using Reinforcement Learning](https://doi.org/10.1007/978-3-030-32251-9_60)
- [Binary Relaxation on Unlabeled Graph Matching: A Twin-VAMP Approach](https://doi.org/10.1109/IEEECONF60004.2024.10942933)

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
| f1 | 0.78027 | 0.84644 | +8.48% |
| precision | 0.79817 | 0.73856 | -7.47% |
| recall | 0.76316 | 0.99123 | +29.89% |
| accuracy | 0.6859 | 0.73718 | +7.48% |
| auroc | 0.65789 | 0.77297 | +17.49% |
| average_precision | 0.8363 | 0.86558 | +3.50% |
| brier | 0.26459 | 0.18318 | -30.77% |
| parameters | 785 | 1.2979e+05 | |
| training_seconds | 0.2974 | 18.551 | |
| cpu_seconds | 0.29688 | 17.078 | |
| batch_inference_seconds | 0.0011636 | 0.10683 | |
| post_fit_rss_mib | 268.19 | 441.19 | |
| process_peak_mib | 276.39 | 462.3 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[20, 22], [27, 87]] to [[2, 40], [1, 113]]. The neural model changes false positives by +18 and false negatives by -26.
Validation-selected thresholds are 0.525 and 0.225.

Train, validation and test F1 for the baseline are 0.986, 0.912 and 0.780. The corresponding neural scores are 0.857, 0.891 and 0.846. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F521` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
