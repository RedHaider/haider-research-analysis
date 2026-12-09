# Classification with reduced lexical evidence

Tuhin Chakrabarty · F554

## Research connection

Deterministically remove every third word, then deduplicate by the resulting text. Spam classification is an editing-related stress test; the target does not measure writing quality.

Selected reference — [AI-Slop to AI-Polish? Aligning Language Models through Edit-Based Writing Rewards and Test-time Computation](https://doi.org/10.48550/arXiv.2504.07532)

Other papers listed in the tracker

- [Creativity Support in the Age of Large Language Models: An Empirical Study Involving Professional Writers](https://doi.org/10.1145/3635636.3656201)
- [How do Humans and Language Models Reason About Creativity? A Comparative Analysis](https://escholarship.org/uc/item/07x4n2j6)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

5,137 examples and 1,536 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 3081 | 2705 / 376 |
| validation | 771 | 677 / 94 |
| test | 1285 | 1128 / 157 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.89542 | 0.85512 | -4.50% |
| precision | 0.91946 | 0.96032 | +4.44% |
| recall | 0.87261 | 0.7707 | -11.68% |
| accuracy | 0.9751 | 0.96809 | -0.72% |
| auroc | 0.97933 | 0.96447 | -1.52% |
| average_precision | 0.95278 | 0.92552 | -2.86% |
| brier | 0.019142 | 0.051488 | +168.97% |
| parameters | 1537 | 4.5376e+05 | |
| training_seconds | 0.52294 | 17.359 | |
| cpu_seconds | 0.5 | 5.4375 | |
| batch_inference_seconds | 0.017916 | 0.053856 | |
| post_fit_rss_mib | 283.23 | 354.71 | |
| process_peak_mib | 395.01 | 395.01 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1116, 12], [20, 137]] to [[1123, 5], [36, 121]]. The neural model changes false positives by -7 and false negatives by +16.
Validation-selected thresholds are 0.575 and 0.900.

Train, validation and test F1 for the baseline are 0.995, 0.958 and 0.895. The corresponding neural scores are 0.922, 0.967 and 0.855. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F554` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
