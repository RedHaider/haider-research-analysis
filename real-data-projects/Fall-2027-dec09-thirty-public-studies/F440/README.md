# Upstairs activity recognition using acceleration-derived features

Morteza Hashemi · F440

## Research connection

Personalized federated learning motivates group shift evaluation. Training is centralized, so it measures generalization rather than federated personalization. Restrict inputs to acceleration-derived features. The wearable loader also masks a contiguous feature block to represent partial measurement availability.

Selected reference — [pFedWN: A Personalized Federated Learning Framework for D2D Wireless Networks With Heterogeneous Data](https://doi.org/10.1109/TON.2026.3662326)

Other papers listed in the tracker

- [An Efficient Distributed Multi-Agent Reinforcement Learning for EV Charging Network Control](https://doi.org/10.1109/Allerton58177.2023.10313469)
- [Personalized Federated Learning-Driven Beamforming Optimization for Integrated Sensing and Communication Systems](https://doi.org/10.1109/CCNC65079.2026.11366459)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

Use official test participants and hold out five training participants for validation. Both models use the released feature vectors, rather than raw sensor histories.

The prepared dataset contains 10,299 examples and 345 model inputs. The three partitions use 10,299 examples. The prepared matrix contained 403,798 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5585 | 4774 / 811 |
| validation | 1767 | 1505 / 262 |
| test | 2947 | 2476 / 471 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.83743 | 0.86813 | +3.67% |
| precision | 0.93229 | 0.89977 | -3.49% |
| recall | 0.76008 | 0.83864 | +10.34% |
| accuracy | 0.95283 | 0.95928 | +0.68% |
| auroc | 0.98988 | 0.98777 | -0.21% |
| average_precision | 0.94022 | 0.9297 | -1.12% |
| brier | 0.029393 | 0.032703 | +11.26% |
| parameters | 346 | 2.632e+05 | |
| training_seconds | 1.1486 | 8.9798 | |
| cpu_seconds | 1.0938 | 7.0625 | |
| batch_inference_seconds | 0.010288 | 0.067045 | |
| post_fit_rss_mib | 276.84 | 352.21 | |
| process_peak_mib | 405.76 | 405.76 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[2450, 26], [113, 358]] to [[2432, 44], [76, 395]]. The neural model changes false positives by +18 and false negatives by -37.
Validation-selected thresholds are 0.850 and 0.825.

Held-out F1 improved (0.8374 to 0.8681). The neural fit took 7.8 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.975, 0.904 and 0.837. The corresponding neural scores are 0.946, 0.846 and 0.868. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F440` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
