# Image classification with a compute comparison

Palden Lama · F495

## Research connection

The edge autoencoder paper motivates measuring fit time, inference time and memory. Predict shirt versus other Fashion-MNIST labels on the official test set. Neither an autoencoder conversion nor target-device performance is evaluated.

Selected reference — [A Converting Autoencoder Toward Low-latency and Energy-efficient DNN Inference at the Edge](https://doi.org/10.1109/IPDPSW63119.2024.00117)

Other papers listed in the tracker

- [Bridging Hardware Barriers in Operating Systems Education through Hybrid Cloud Infrastructure](https://doi.org/10.1145/3770761.3777182)
- [Performance Isolation of Data-Intensive Scale-out Applications in a Multi-tenant Cloud](https://doi.org/10.1109/IPDPS.2018.00019)

## Dataset and split

[Public data source](https://github.com/zalandoresearch/fashion-mnist)

8,200 examples and 784 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5100 | 4547 / 553 |
| validation | 1300 | 1156 / 144 |
| test | 1800 | 1604 / 196 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.56209 | 0.49624 | -11.72% |
| precision | 0.49049 | 0.39286 | -19.91% |
| recall | 0.65816 | 0.67347 | +2.33% |
| accuracy | 0.88833 | 0.85111 | -4.19% |
| auroc | 0.91111 | 0.89154 | -2.15% |
| average_precision | 0.56172 | 0.49043 | -12.69% |
| brier | 0.1051 | 0.14793 | +40.74% |
| parameters | 785 | 1.2979e+05 | |
| training_seconds | 6.21 | 150.6 | |
| cpu_seconds | 6.0469 | 145.7 | |
| batch_inference_seconds | 0.011547 | 1.6896 | |
| post_fit_rss_mib | 292.54 | 448.33 | |
| process_peak_mib | 385.14 | 500.42 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1470, 134], [67, 129]] to [[1400, 204], [64, 132]]. The neural model changes false positives by +70 and false negatives by -3.
Validation-selected thresholds are 0.675 and 0.700.

Train, validation and test F1 for the baseline are 0.672, 0.630 and 0.562. The corresponding neural scores are 0.510, 0.560 and 0.496. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F495` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
