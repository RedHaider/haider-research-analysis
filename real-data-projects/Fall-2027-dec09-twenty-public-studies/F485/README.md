# Gas recognition on later sensor batches

David Porfirio · F485

## Research connection

Nose Knows motivates interpreting appliance-scale chemical sensing data. Predict a documented gas class across acquisition batches. The result does not validate indoor air-quality sensing or a robot interface.

Selected reference — [Nose Knows: A Human-Centered Robotic Air Quality Monitor](https://doi.org/10.1145/3776734.3794605)

Other papers listed in the tracker

- [Uncertainty Expression for Human-Robot Task Communication](https://dl.acm.org/doi/10.5555/3709347.3743805)
- [Guidelines for a Human-Robot Interaction Specification Language](https://doi.org/10.1109/RO-MAN57019.2023.10309563)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset)

13,910 examples and 128 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5933 | 4708 / 1225 |
| validation | 3907 | 3228 / 679 |
| test | 4070 | 3409 / 661 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.67507 | 0.63172 | -6.42% |
| precision | 0.60094 | 0.55204 | -8.14% |
| recall | 0.77005 | 0.73828 | -4.13% |
| accuracy | 0.87961 | 0.8602 | -2.21% |
| auroc | 0.91777 | 0.90077 | -1.85% |
| average_precision | 0.63579 | 0.77609 | +22.07% |
| brier | 0.15106 | 0.16769 | +11.01% |
| parameters | 129 | 2.2848e+05 | |
| training_seconds | 0.55049 | 34.508 | |
| cpu_seconds | 0.53125 | 9.9219 | |
| batch_inference_seconds | 0.0038429 | 0.077408 | |
| post_fit_rss_mib | 275.52 | 346.31 | |
| process_peak_mib | 310.23 | 348.68 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[3071, 338], [152, 509]] to [[3013, 396], [173, 488]]. The neural model changes false positives by +58 and false negatives by +21.
Validation-selected thresholds are 0.775 and 0.950.

Train, validation and test F1 for the baseline are 0.970, 0.996 and 0.675. The corresponding neural scores are 0.992, 0.998 and 0.632. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F485` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.4535 for the tree and 0.6317 for the neural model.
