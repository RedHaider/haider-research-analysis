# Bag recognition after removing image regions

Yapeng Tian · F506

## Research connection

Token pruning motivates testing image recognition with reduced input. Compare CNN and linear baselines on images after removing a fixed quadrant. This does not measure token pruning or a multimodal model.

Selected reference — [Language-Guided Adaptive Vision Token Pruning for Efficient Multimodal Large Language Models](https://doi.org/10.1007/978-981-96-8186-0_9)

Other papers listed in the tracker

- [Vision Token Reduction via Attention-Driven Self-Compression for Efficient Multimodal Large Language Models](https://doi.org/10.48550/arXiv.2602.12618)
- [Modality-Inconsistent Continual Learning of Multimodal Large Language Models](https://doi.org/10.48550/arXiv.2412.13050)

## Dataset and split

[Public data source](https://github.com/zalandoresearch/fashion-mnist)

8,200 examples and 784 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5100 | 4598 / 502 |
| validation | 1300 | 1171 / 129 |
| test | 1800 | 1603 / 197 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.86933 | 0.89796 | +3.29% |
| precision | 0.91573 | 0.90256 | -1.44% |
| recall | 0.82741 | 0.8934 | +7.98% |
| accuracy | 0.97278 | 0.97778 | +0.51% |
| auroc | 0.99195 | 0.99122 | -0.07% |
| average_precision | 0.94146 | 0.94773 | +0.67% |
| brier | 0.021721 | 0.020852 | -4.00% |
| parameters | 785 | 1.2979e+05 | |
| training_seconds | 2.1341 | 155.02 | |
| cpu_seconds | 2.0781 | 150.75 | |
| batch_inference_seconds | 0.012359 | 1.3145 | |
| post_fit_rss_mib | 293.19 | 451.81 | |
| process_peak_mib | 385.84 | 498.09 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1588, 15], [34, 163]] to [[1584, 19], [21, 176]]. The neural model changes false positives by +4 and false negatives by -13.
Validation-selected thresholds are 0.775 and 0.650.

Train, validation and test F1 for the baseline are 0.980, 0.893 and 0.869. The corresponding neural scores are 0.904, 0.882 and 0.898. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F506` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
