# Seasonal purchase ranking

Sujoy Sikdar · F550

## Research connection

The study asks how well a learned ranking of shopper outcomes travels to a later seasonal segment. This is a proxy for ranking performance; it does not model time-to-rank or social choice.

Selected reference — [Minimizing Time-to-Rank: A Learning and Recommendation Approach](https://doi.org/10.24963/ijcai.2019/195)

Other papers listed in the tracker

- [Optimal Multi-Attribute Decision Making in Social Choice Problems](https://doi.org/10.24963/ijcai.2018/835)
- [Optimal Decision Making with CP-nets and PCP-nets](https://dl.acm.org/citation.cfm?id=3091422)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)

12,205 examples and 64 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 6520 | 5789 / 731 |
| validation | 997 | 796 / 201 |
| test | 4688 | 3712 / 976 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.42146 | 0.41743 | -0.96% |
| precision | 0.32149 | 0.2747 | -14.55% |
| recall | 0.61168 | 0.86885 | +42.04% |
| accuracy | 0.65038 | 0.49509 | -23.88% |
| auroc | 0.69242 | 0.65746 | -5.05% |
| average_precision | 0.33041 | 0.29397 | -11.03% |
| brier | 0.23715 | 0.28746 | +21.21% |
| parameters | 65 | 2.1824e+05 | |
| training_seconds | 0.126 | 22.567 | |
| cpu_seconds | 0.125 | 9.1094 | |
| batch_inference_seconds | 0.0039929 | 0.11727 | |
| post_fit_rss_mib | 263.69 | 339.26 | |
| process_peak_mib | 287.34 | 341.49 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[2452, 1260], [379, 597]] to [[1473, 2239], [128, 848]]. The neural model changes false positives by +979 and false negatives by -251.
Validation-selected thresholds are 0.575 and 0.475.

Train, validation and test F1 for the baseline are 0.340, 0.359 and 0.421. The corresponding neural scores are 0.319, 0.364 and 0.417. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F550` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
