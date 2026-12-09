# Classify stair descent among walking activities

Nirmalya Roy · F519

## Research connection

The activity recognition survey motivates comparing models under person shift. The benchmark records controlled smartphone activities. Drop all static windows; compare descent with level walking and stair ascent on new participants.

Selected reference — [Recent trends in machine learning for human activity recognition - A survey](https://doi.org/10.1002/widm.1254)

Other papers listed in the tracker

- [Recent Advancements in Machine Learning for Cybercrime Prediction](https://doi.org/10.1080/08874417.2023.2270457)
- [Crime Prediction Using Machine Learning and Deep Learning: A Systematic Review and Future Directions](https://doi.org/10.1109/ACCESS.2023.3286344)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

Use official test participants and hold out five training participants for validation. Both models use the released feature vectors, rather than raw sensor histories.

The prepared dataset contains 10,299 examples and 561 model inputs. The three partitions use 4,672 examples. The prepared matrix contained 462,228 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 2404 | 1680 / 724 |
| validation | 881 | 619 / 262 |
| test | 1387 | 967 / 420 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.95406 | 0.88532 | -7.21% |
| precision | 0.94406 | 0.85398 | -9.54% |
| recall | 0.96429 | 0.91905 | -4.69% |
| accuracy | 0.97188 | 0.9279 | -4.53% |
| auroc | 0.99719 | 0.96839 | -2.89% |
| average_precision | 0.99405 | 0.92703 | -6.74% |
| brier | 0.025983 | 0.06978 | +168.56% |
| parameters | 562 | 2.9776e+05 | |
| training_seconds | 0.35142 | 6.5449 | |
| cpu_seconds | 0.32812 | 5.1406 | |
| batch_inference_seconds | 0.0070866 | 0.030751 | |
| post_fit_rss_mib | 284.75 | 362.27 | |
| process_peak_mib | 405.38 | 405.38 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[943, 24], [15, 405]] to [[901, 66], [34, 386]]. The neural model changes false positives by +42 and false negatives by +19.
Validation-selected thresholds are 0.050 and 0.050.

Held-out F1 declined (0.9541 to 0.8853). The neural fit took 18.6 times the baseline fit time.

Train, validation and test F1 for the baseline are 1.000, 0.905 and 0.954. The corresponding neural scores are 0.984, 0.940 and 0.885. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F519` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
