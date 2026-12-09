# Stair-ascent classification for unseen participants

Tim Oates · F511

## Research connection

Representative pattern mining motivates a sensor classification comparison. The dataset provides precomputed inertial features. This does not evaluate the RPM algorithm.

Selected reference — [RPM: Representative Pattern Mining for Efficient Time Series Classification](https://doi.org/10.5441/002/edbt.2016.19)

Other papers listed in the tracker

- [Imaging Time-Series to Improve Classification and Imputation](https://ijcai.org/Abstract/15/553)
- [Time Warping Symbolic Aggregation Approximation with Bag-of-Patterns Representation for Time Series Classification](https://doi.org/10.1109/ICMLA.2014.49)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

10,299 examples and 561 model inputs. The experiment contained 659,136 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5615 | 4791 / 824 |
| validation | 1737 | 1488 / 249 |
| test | 2947 | 2476 / 471 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.9422 | 0.93878 | -0.36% |
| precision | 0.96861 | 0.95 | -1.92% |
| recall | 0.9172 | 0.92781 | +1.16% |
| accuracy | 0.98202 | 0.98066 | -0.14% |
| auroc | 0.99808 | 0.99527 | -0.28% |
| average_precision | 0.98094 | 0.97953 | -0.14% |
| brier | 0.010219 | 0.017694 | +73.15% |
| parameters | 562 | 2.9776e+05 | |
| training_seconds | 0.98604 | 11.386 | |
| cpu_seconds | 0.96875 | 9.5156 | |
| batch_inference_seconds | 0.01371 | 0.073474 | |
| post_fit_rss_mib | 284.58 | 362.54 | |
| process_peak_mib | 405.3 | 405.3 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[2462, 14], [39, 432]] to [[2453, 23], [34, 437]]. The neural model changes false positives by +9 and false negatives by -5.
Validation-selected thresholds are 0.675 and 0.425.

Train, validation and test F1 for the baseline are 0.999, 0.785 and 0.942. The corresponding neural scores are 0.999, 0.798 and 0.939. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F511` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
