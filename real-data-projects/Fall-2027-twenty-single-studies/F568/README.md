# Classification after changing word order

Parisa Kordjamshidi · F568

## Research connection

Apply a fixed within-message word order permutation as an input stress test. This tests lexical ordering effects. It does not measure spatial reasoning or verify temporal relations.

Selected reference — [Representation, Learning and Reasoning on Spatial Language for Downstream NLP Tasks](https://aclanthology.org/2020.emnlp-tutorials.5/)

Other papers listed in the tracker

- [Spatial and Temporal Reasoning with LLMs for Natural Language Comprehension and Grounding](https://ceur-ws.org/Vol-3475/keynote1.pdf)
- [Complex Reasoning over Vision and Language -Leveraging Neurosymbolic AI](https://doi.org/10.1609/aaai.v40i46.41326)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

5,159 examples and 1,536 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 3095 | 2710 / 385 |
| validation | 774 | 678 / 96 |
| test | 1290 | 1129 / 161 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.94603 | 0.88824 | -6.11% |
| precision | 0.96753 | 0.84358 | -12.81% |
| recall | 0.92547 | 0.93789 | +1.34% |
| accuracy | 0.98682 | 0.97054 | -1.65% |
| auroc | 0.99764 | 0.99041 | -0.73% |
| average_precision | 0.98853 | 0.96871 | -2.01% |
| brier | 0.020991 | 0.036195 | +72.44% |
| parameters | 1537 | 4.5376e+05 | |
| training_seconds | 0.48975 | 8.2967 | |
| cpu_seconds | 0.4375 | 6.7031 | |
| batch_inference_seconds | 0.017804 | 0.048513 | |
| post_fit_rss_mib | 282.86 | 352.41 | |
| process_peak_mib | 395.19 | 395.19 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1124, 5], [12, 149]] to [[1101, 28], [10, 151]]. The neural model changes false positives by +23 and false negatives by -2.
Validation-selected thresholds are 0.525 and 0.925.

Train, validation and test F1 for the baseline are 0.973, 0.951 and 0.946. The corresponding neural scores are 0.982, 0.916 and 0.888. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F568` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
