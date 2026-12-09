# Detection of lying versus other observed activities

Jason Wiese · F581

## Research connection

Predict the source activity label from participant-disjoint inertial observations. This is a controlled context-detection proxy. There is no adaptive intervention or patient benefit measurement.

Selected reference — [Ask the Users: A Case Study of Leveraging User-Centered Design for Designing Just-in-Time Adaptive Interventions (JITAIs)](https://doi.org/10.1145/3534612)

Other papers listed in the tracker

- [The Impact of Spinal Cord Injury on Participation in Human-Centered Research](https://doi.org/10.1145/3461778.3462122)
- [It Made Me Feel So Much More at Home Here: Patient Perspectives on Smart Home Technology Deployed at Scale in a Rehabilitation Hospital](https://doi.org/10.1145/3544548.3580757)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

10,299 examples and 561 model inputs. The experiment contained 461,847 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5572 | 4493 / 1079 |
| validation | 1780 | 1452 / 328 |
| test | 2947 | 2410 / 537 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.99721 | 0.99628 | -0.09% |
| precision | 0.99444 | 0.99628 | +0.18% |
| recall | 1 | 0.99628 | -0.37% |
| accuracy | 0.99898 | 0.99864 | -0.03% |
| auroc | 1 | 0.99998 | -0.00% |
| average_precision | 0.99998 | 0.99992 | -0.01% |
| brier | 0.00044721 | 0.0012769 | +185.52% |
| parameters | 562 | 2.9776e+05 | |
| training_seconds | 0.77729 | 14.041 | |
| cpu_seconds | 0.73438 | 8.2188 | |
| batch_inference_seconds | 0.017915 | 0.06818 | |
| post_fit_rss_mib | 280.28 | 358.33 | |
| process_peak_mib | 401.15 | 401.15 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[2407, 3], [0, 537]] to [[2408, 2], [2, 535]]. The neural model changes false positives by -1 and false negatives by +2.
Validation-selected thresholds are 0.075 and 0.075.

Train, validation and test F1 for the baseline are 0.985, 1.000 and 0.997. The corresponding neural scores are 0.999, 1.000 and 0.996. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F581` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
