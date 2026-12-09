# Walking recognition with incomplete inertial inputs

Scott Niekum · F565

## Research connection

Use the official subject split, select validation subjects from the training group, and mask a fixed share of feature entries. This tests inference from observations without collecting demonstrations or training a policy.

Selected reference — [Learning from Corrective Demonstrations](https://doi.org/10.1109/HRI.2019.8673287)

Other papers listed in the tracker

- [Extrapolating Beyond Suboptimal Demonstrations via Inverse Reinforcement Learning from Observations](https://proceedings.mlr.press/v97/brown19a.html)
- [Better-than-Demonstrator Imitation Learning via Automatically-Ranked Demonstrations](https://proceedings.mlr.press/v100/brown20a.html)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

10,299 examples and 561 model inputs. The experiment contained 461,545 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5612 | 4714 / 898 |
| validation | 1740 | 1412 / 328 |
| test | 2947 | 2451 / 496 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.93768 | 0.95874 | +2.25% |
| precision | 0.89397 | 0.93487 | +4.57% |
| recall | 0.98589 | 0.98387 | -0.20% |
| accuracy | 0.97794 | 0.98575 | +0.80% |
| auroc | 0.99894 | 0.99852 | -0.04% |
| average_precision | 0.99521 | 0.99306 | -0.22% |
| brier | 0.015619 | 0.014135 | -9.50% |
| parameters | 562 | 2.9776e+05 | |
| training_seconds | 1.0911 | 14.818 | |
| cpu_seconds | 1.0312 | 12.625 | |
| batch_inference_seconds | 0.015998 | 0.084931 | |
| post_fit_rss_mib | 280.94 | 358.02 | |
| process_peak_mib | 401.74 | 401.74 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[2393, 58], [7, 489]] to [[2417, 34], [8, 488]]. The neural model changes false positives by -24 and false negatives by +1.
Validation-selected thresholds are 0.425 and 0.625.

Train, validation and test F1 for the baseline are 1.000, 0.995 and 0.938. The corresponding neural scores are 0.998, 1.000 and 0.959. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F565` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
