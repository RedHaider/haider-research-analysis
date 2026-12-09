# Digit recognition with an occluded corner

Alvaro Velasquez · F560

## Research connection

Apply identical fixed corner occlusion to both model families. Recognition of handwritten digit 4 is a simple visual robustness proxy and does not measure contextual object detection.

Selected reference — [Zero-Shot Detection of Out-of-Context Objects Using Foundation Models](https://doi.org/10.1109/WACV61041.2025.00890)

Other papers listed in the tracker

- [Combining AI Control Systems and Human Decision Support via Robustness and Criticality](https://doi.org/10.48550/arXiv.2407.03210)
- [Data-Driven Robust Multi-Agent Reinforcement Learning](https://doi.org/10.1109/MLSP55214.2022.9943500)

## Dataset and split

[Public data source](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

1,797 examples and 64 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 1077 | 968 / 109 |
| validation | 270 | 243 / 27 |
| test | 450 | 405 / 45 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.97826 | 0.96629 | -1.22% |
| precision | 0.95745 | 0.97727 | +2.07% |
| recall | 1 | 0.95556 | -4.44% |
| accuracy | 0.99556 | 0.99333 | -0.22% |
| auroc | 1 | 0.99912 | -0.09% |
| average_precision | 1 | 0.99258 | -0.74% |
| brier | 0.0025229 | 0.0073893 | +192.88% |
| parameters | 65 | 1.2979e+05 | |
| training_seconds | 0.062357 | 9.0754 | |
| cpu_seconds | 0.0625 | 7.375 | |
| batch_inference_seconds | 0.0010718 | 0.039591 | |
| post_fit_rss_mib | 259.82 | 349.62 | |
| process_peak_mib | 259.83 | 349.79 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[403, 2], [0, 45]] to [[404, 1], [2, 43]]. The neural model changes false positives by -1 and false negatives by +2.
Validation-selected thresholds are 0.275 and 0.675.

Train, validation and test F1 for the baseline are 0.973, 1.000 and 0.978. The corresponding neural scores are 0.959, 0.981 and 0.966. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F560` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
