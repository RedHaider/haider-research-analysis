# Speech command recognition with fewer labeled training examples

Antonios Anastasopoulos · F482

## Research connection

The low-resource NLU paper motivates a limited-label benchmark. Detect the spoken command yes in a fixed speaker-disjoint split. Speech command classification is a proxy for low-resource language understanding.

Selected reference — [Investigating Meta-Learning Algorithms for Low-Resource Natural Language Understanding Tasks](https://doi.org/10.18653/v1/D19-1112)

Other papers listed in the tracker

- [CMULAB: An Open-Source Framework for Training and Deployment of Natural Language Processing Models](https://doi.org/10.48550/arXiv.2404.02408)
- [Machine Translation into Low-resource Language Varieties](https://aclanthology.org/2021.acl-short.16)

## Dataset and split

[Public data source](https://www.tensorflow.org/tutorials/audio/simple_audio)

4,400 examples and 320 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 495 | 450 / 45 |
| validation | 921 | 806 / 115 |
| test | 872 | 764 / 108 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.58883 | 0.57708 | -2.00% |
| precision | 0.65169 | 0.50345 | -22.75% |
| recall | 0.53704 | 0.67593 | +25.86% |
| accuracy | 0.90711 | 0.87729 | -3.29% |
| auroc | 0.90796 | 0.88251 | -2.80% |
| average_precision | 0.62575 | 0.6375 | +1.88% |
| brier | 0.10447 | 0.12817 | +22.68% |
| parameters | 321 | 1.2979e+05 | |
| training_seconds | 0.10983 | 17.866 | |
| cpu_seconds | 0.10938 | 11.078 | |
| batch_inference_seconds | 0.0023517 | 0.27144 | |
| post_fit_rss_mib | 282.95 | 414.13 | |
| process_peak_mib | 289.19 | 415.25 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[733, 31], [50, 58]] to [[692, 72], [35, 73]]. The neural model changes false positives by +41 and false negatives by -15.
Validation-selected thresholds are 0.675 and 0.625.

Train, validation and test F1 for the baseline are 0.742, 0.651 and 0.589. The corresponding neural scores are 0.518, 0.657 and 0.577. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F482` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
