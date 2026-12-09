# Classification with a strict token budget

Trevor Cohen · F582

## Research connection

Restrict the representation to the first four tokens and check classification on held-out messages. This measures performance with sparse lexical evidence. It does not generate or evaluate lay summaries.

Selected reference — [Retrieval augmentation of large language models for lay language generation](https://doi.org/10.1016/j.jbi.2023.104580)

Other papers listed in the tracker

- [A Tale of Two Perplexities: Sensitivity of Neural Language Models to Lexical Retrieval Deficits in Dementia of the Alzheimer's Type](https://aclanthology.org/2020.acl-main.176/)
- [Perplexity and proximity: Large language model perplexity complements semantic distance metrics for the detection of incoherent speech](https://doi.org/10.1016/j.jbi.2025.104899)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

4,933 examples and 1,536 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 2959 | 2665 / 294 |
| validation | 740 | 667 / 73 |
| test | 1234 | 1112 / 122 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.63359 | 0.60169 | -5.03% |
| precision | 0.59286 | 0.62281 | +5.05% |
| recall | 0.68033 | 0.58197 | -14.46% |
| accuracy | 0.9222 | 0.92382 | +0.18% |
| auroc | 0.91611 | 0.90778 | -0.91% |
| average_precision | 0.69926 | 0.70241 | +0.45% |
| brier | 0.092008 | 0.11251 | +22.28% |
| parameters | 1537 | 4.5376e+05 | |
| training_seconds | 0.48962 | 6.4478 | |
| cpu_seconds | 0.46875 | 5.1875 | |
| batch_inference_seconds | 0.012631 | 0.039844 | |
| post_fit_rss_mib | 297.3 | 371.07 | |
| process_peak_mib | 403.88 | 403.88 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1055, 57], [39, 83]] to [[1069, 43], [51, 71]]. The neural model changes false positives by -14 and false negatives by +12.
Validation-selected thresholds are 0.575 and 0.950.

Train, validation and test F1 for the baseline are 0.819, 0.720 and 0.634. The corresponding neural scores are 0.867, 0.725 and 0.602. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F582` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
