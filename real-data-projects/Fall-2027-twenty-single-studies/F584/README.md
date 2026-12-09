# Activity recognition when consecutive features are unavailable

Alessandro Roncone · F584

## Research connection

Use the disjoint smartphone participant split with a seeded block mask in each window. This evaluates prediction from incomplete inertial observations. It does not train a robot or characterize contact.

Selected reference — [Toward Human-Like Robot Learning](https://doi.org/10.1007/978-3-319-91947-8_8)

Other papers listed in the tracker

- [Compact Real-time Avoidance on a Humanoid Robot for Human-robot Interaction](https://doi.org/10.1145/3171221.3171245)
- [Contact Anticipation for Physical Human-Robot Interaction with Robotic Manipulators using Onboard Proximity Sensors](https://doi.org/10.1109/IROS51168.2021.9636130)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

10,299 examples and 561 model inputs. The experiment contained 659,136 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5532 | 4718 / 814 |
| validation | 1820 | 1561 / 259 |
| test | 2947 | 2476 / 471 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.85005 | 0.8499 | -0.02% |
| precision | 0.82863 | 0.81359 | -1.81% |
| recall | 0.87261 | 0.8896 | +1.95% |
| accuracy | 0.9508 | 0.94978 | -0.11% |
| auroc | 0.98521 | 0.98524 | +0.00% |
| average_precision | 0.91993 | 0.93952 | +2.13% |
| brier | 0.041608 | 0.038537 | -7.38% |
| parameters | 562 | 2.9776e+05 | |
| training_seconds | 0.94587 | 6.922 | |
| cpu_seconds | 0.9375 | 5.7812 | |
| batch_inference_seconds | 0.013259 | 0.052706 | |
| post_fit_rss_mib | 281.59 | 358.85 | |
| process_peak_mib | 402.17 | 402.17 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[2391, 85], [60, 411]] to [[2380, 96], [52, 419]]. The neural model changes false positives by +11 and false negatives by -8.
Validation-selected thresholds are 0.125 and 0.250.

Train, validation and test F1 for the baseline are 0.945, 0.921 and 0.850. The corresponding neural scores are 0.944, 0.954 and 0.850. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F584` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
