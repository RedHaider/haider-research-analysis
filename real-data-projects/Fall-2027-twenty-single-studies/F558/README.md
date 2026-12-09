# Classification from a message prefix

Steven Skiena · F558

## Research connection

Retain up to eight words per message and deduplicate before splitting. This measures information loss under truncation. Novel-chapter segmentation is outside the task.

Selected reference — [Chapter Captor: Text Segmentation in Novels](https://aclanthology.org/2020.emnlp-main.672/)

Other papers listed in the tracker

- [Statistical methodology for ribosomal frameshift detection](https://doi.org/10.1145/3535508.3545529)
- [Subset Node Representation Learning over Large Dynamic Graphs](https://doi.org/10.1145/3447548.3467393)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

5,054 examples and 1,536 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 3032 | 2703 / 329 |
| validation | 758 | 676 / 82 |
| test | 1264 | 1127 / 137 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.8 | 0.71245 | -10.94% |
| precision | 0.90741 | 0.86458 | -4.72% |
| recall | 0.71533 | 0.60584 | -15.31% |
| accuracy | 0.96123 | 0.94699 | -1.48% |
| auroc | 0.9526 | 0.94125 | -1.19% |
| average_precision | 0.85227 | 0.81361 | -4.54% |
| brier | 0.067233 | 0.098975 | +47.21% |
| parameters | 1537 | 4.5376e+05 | |
| training_seconds | 0.66545 | 8.446 | |
| cpu_seconds | 0.67188 | 5.7969 | |
| batch_inference_seconds | 0.017781 | 0.053745 | |
| post_fit_rss_mib | 298.65 | 369.79 | |
| process_peak_mib | 407.83 | 407.83 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1117, 10], [39, 98]] to [[1114, 13], [54, 83]]. The neural model changes false positives by +3 and false negatives by +15.
Validation-selected thresholds are 0.675 and 0.900.

Train, validation and test F1 for the baseline are 0.855, 0.697 and 0.800. The corresponding neural scores are 0.810, 0.681 and 0.712. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F558` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
