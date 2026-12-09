# Standing activity recognition with partially observed inertial features

Kevin Desai · F493

## Research connection

The paper uses machine perception to analyze behavior. This benchmark uses only the public standing label from adult smartphone recordings. It contains no child or self-injury labels and cannot support behavioral screening claims.

Selected reference — [Applying Computer Vision to Analyze Self-Injurious Behaviors in Children with Autism Spectrum Disorder](https://doi.org/10.1109/WACVW65960.2025.00007)

Other papers listed in the tracker

- [To Agree or To Be Right? The Grounding-Sycophancy Tradeoff in Medical Vision-Language Models](https://doi.org/10.48550/arXiv.2603.22623)
- [Multimodal Data Streaming using Visual IoTs and Wearables for Telerehabilitation and Teletreatment](https://doi.org/10.23919/WAC50355.2021.9559516)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

10,299 examples and 561 model inputs. The experiment contained 462,558 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5473 | 4434 / 1039 |
| validation | 1879 | 1544 / 335 |
| test | 2947 | 2415 / 532 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.89555 | 0.88414 | -1.27% |
| precision | 0.86643 | 0.84068 | -2.97% |
| recall | 0.92669 | 0.93233 | +0.61% |
| accuracy | 0.96098 | 0.95589 | -0.53% |
| auroc | 0.9904 | 0.98984 | -0.06% |
| average_precision | 0.95213 | 0.95199 | -0.01% |
| brier | 0.038707 | 0.066732 | +72.40% |
| parameters | 562 | 2.9776e+05 | |
| training_seconds | 2.433 | 13.768 | |
| cpu_seconds | 2.3281 | 11.797 | |
| batch_inference_seconds | 0.016568 | 0.070695 | |
| post_fit_rss_mib | 284.54 | 362.35 | |
| process_peak_mib | 405.53 | 405.53 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[2339, 76], [39, 493]] to [[2321, 94], [36, 496]]. The neural model changes false positives by +18 and false negatives by -3.
Validation-selected thresholds are 0.775 and 0.950.

Train, validation and test F1 for the baseline are 0.974, 0.942 and 0.896. The corresponding neural scores are 0.957, 0.916 and 0.884. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F493` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
