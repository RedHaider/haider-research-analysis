# Normal-label prediction on patient-disjoint ECG features

Barbara Di Eugenio · F573

## Research connection

Join PTB-XL records and features by record ID and train and test on published patient-separated folds. This is an ECG signal benchmark. There is no clinical text, early-risk outcome, or diagnostic deployment evaluation.

Selected reference — [Early Risk Prediction with Temporally and Contextually Grounded Clinical Language Processing](https://doi.org/10.48550/arXiv.2511.22038)

Other papers listed in the tracker

- [DeepZensols: Deep Natural Language Processing Framework](https://arxiv.org/abs/2109.03383)
- [Robust Natural Language Processing for Urban Trip Planning](https://doi.org/10.1080/08839514.2015.1082280)

## Dataset and split

[Public data source](https://physionet.org/content/ptb-xl/1.0.3/)

21,799 examples and 782 model inputs. The experiment contained 11,690 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 17418 | 9822 / 7596 |
| validation | 2183 | 1228 / 955 |
| test | 2198 | 1235 / 963 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.84406 | 0.84131 | -0.33% |
| precision | 0.78042 | 0.76778 | -1.62% |
| recall | 0.919 | 0.93043 | +1.24% |
| accuracy | 0.85123 | 0.84622 | -0.59% |
| auroc | 0.92935 | 0.94056 | +1.21% |
| average_precision | 0.88364 | 0.9168 | +3.75% |
| brier | 0.10844 | 0.10789 | -0.51% |
| parameters | 783 | 3.3312e+05 | |
| training_seconds | 17.385 | 18.189 | |
| cpu_seconds | 17.188 | 16.734 | |
| batch_inference_seconds | 0.022701 | 0.068846 | |
| post_fit_rss_mib | 144.76 | 290.1 | |
| process_peak_mib | 632.99 | 632.99 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[986, 249], [78, 885]] to [[964, 271], [67, 896]]. The neural model changes false positives by +22 and false negatives by -11.
Validation-selected thresholds are 0.550 and 0.525.

Train, validation and test F1 for the baseline are 0.874, 0.847 and 0.844. The corresponding neural scores are 0.892, 0.859 and 0.841. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F573` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
