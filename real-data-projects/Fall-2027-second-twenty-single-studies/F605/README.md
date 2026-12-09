# Text classification with punctuation removed

Hae-Na Lee · F605

## Research connection

Study how much prediction survives a presentation transformation on public text. This is a machine benchmark and does not evaluate chart readability or outcomes for people with low vision.

Selected reference — [Improving Usability of Data Charts in Multimodal Documents for Low Vision Users](https://doi.org/10.1145/3678957.3685714)

Other papers listed in the tracker

- [Examining Inclusive Computing Education for Blind Students in India](https://doi.org/10.1145/3770762.3772669)
- [Customizable Tabular Access to Web Data Records for Convenient Low-vision Screen Magnifier Interaction](https://doi.org/10.1145/3517044)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

5,129 examples and 1,536 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 3076 | 2698 / 378 |
| validation | 770 | 676 / 94 |
| test | 1283 | 1126 / 157 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.91692 | 0.92508 | +0.89% |
| precision | 0.8869 | 0.94667 | +6.74% |
| recall | 0.94904 | 0.90446 | -4.70% |
| accuracy | 0.97896 | 0.98207 | +0.32% |
| auroc | 0.99322 | 0.9917 | -0.15% |
| average_precision | 0.98092 | 0.96939 | -1.18% |
| brier | 0.022319 | 0.019971 | -10.52% |
| parameters | 1537 | 4.5376e+05 | |
| training_seconds | 0.31987 | 7.7676 | |
| cpu_seconds | 0.32812 | 6.4531 | |
| batch_inference_seconds | 0.011117 | 0.047853 | |
| post_fit_rss_mib | 301.46 | 371.4 | |
| process_peak_mib | 412.25 | 412.25 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1107, 19], [8, 149]] to [[1118, 8], [15, 142]]. The neural model changes false positives by -11 and false negatives by +7.
Validation-selected thresholds are 0.425 and 0.775.

Train, validation and test F1 for the baseline are 0.965, 0.963 and 0.917. The corresponding neural scores are 0.977, 0.928 and 0.925. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F605` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
