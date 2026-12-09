# Text classification from partial messages

Hui Guan · F561

## Research connection

Retain only the final half of each message to study incomplete text inputs. There is no subtree-exchange augmentation or translation accuracy measurement.

Selected reference — [A Data Augmentation Method Based on Sub-tree Exchange for Low-Resource Neural Machine Translation](https://doi.org/10.1007/978-981-99-4752-2_53)

Other papers listed in the tracker

- [Overcoming extrapolation challenges of deep learning by incorporating physics in protein sequence-function modeling](https://doi.org/10.1371/journal.pcbi.1013728)
- [Automatic Requirement Dependency Extraction Based on Integrated Active Learning Strategies](https://doi.org/10.1007/s11633-023-1420-1)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

5,125 examples and 1,536 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 3074 | 2696 / 378 |
| validation | 769 | 675 / 94 |
| test | 1282 | 1124 / 158 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.92355 | 0.90554 | -1.95% |
| precision | 0.89349 | 0.93289 | +4.41% |
| recall | 0.9557 | 0.87975 | -7.95% |
| accuracy | 0.9805 | 0.97738 | -0.32% |
| auroc | 0.9898 | 0.98293 | -0.69% |
| average_precision | 0.97611 | 0.95455 | -2.21% |
| brier | 0.02714 | 0.033371 | +22.96% |
| parameters | 1537 | 4.5376e+05 | |
| training_seconds | 0.55088 | 7.9872 | |
| cpu_seconds | 0.53125 | 6.2188 | |
| batch_inference_seconds | 0.017448 | 0.064287 | |
| post_fit_rss_mib | 301.13 | 370.85 | |
| process_peak_mib | 411.85 | 411.85 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1106, 18], [7, 151]] to [[1114, 10], [19, 139]]. The neural model changes false positives by -8 and false negatives by +12.
Validation-selected thresholds are 0.425 and 0.950.

Train, validation and test F1 for the baseline are 0.943, 0.901 and 0.924. The corresponding neural scores are 0.943, 0.880 and 0.906. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F561` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
