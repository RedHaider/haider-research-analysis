# Political topic detection on held-out Usenet posts

Chengkai Li · F404

## Research connection

RATSD motivates text modeling with factual claims. This evaluates topic detection and cannot assess stance or truthfulness.

Selected reference — [RATSD: Retrieval Augmented Truthfulness Stance Detection from Social Media Posts Toward Factual Claims](https://aclanthology.org/2025.findings-naacl.187/)

Other papers listed in the tracker

- [Comprehensive Analysis of Freebase and Dataset Creation for Robust Evaluation of Knowledge Graph Link Prediction Models](https://doi.org/10.1007/978-3-031-47243-5_7)
- [TSD-CT: A Benchmark Dataset for Truthfulness Stance Detection](https://doi.org/10.1145/3746252.3761622)

## Dataset and split

[Public data source](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset)

Remove headers, footers and quoted blocks. Normalize and deduplicate exact text across splits, fit TF-IDF on the training subset, and use the official dated test set. Topic and writing-style overlap can persist.

The prepared dataset contains 18,253 examples and 1,800 model inputs. The three partitions use 18,253 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 8446 | 8097 / 349 |
| validation | 2524 | 2420 / 104 |
| test | 7283 | 6980 / 303 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.31111 | 0.26151 | -15.94% |
| precision | 0.28226 | 0.29583 | +4.81% |
| recall | 0.34653 | 0.23432 | -32.38% |
| accuracy | 0.93615 | 0.94494 | +0.94% |
| auroc | 0.84488 | 0.83932 | -0.66% |
| average_precision | 0.2621 | 0.24088 | -8.10% |
| brier | 0.077672 | 0.10644 | +37.04% |
| parameters | 1801 | 4.96e+05 | |
| training_seconds | 2.122 | 15.161 | |
| cpu_seconds | 2.0156 | 13.594 | |
| batch_inference_seconds | 0.12267 | 0.32578 | |
| post_fit_rss_mib | 405.39 | 469.43 | |
| process_peak_mib | 582.77 | 582.77 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[6713, 267], [198, 105]] to [[6811, 169], [232, 71]]. The neural model changes false positives by -98 and false negatives by +34.
Validation-selected thresholds are 0.625 and 0.850.

Held-out F1 declined (0.3111 to 0.2615). The neural fit took 7.1 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.740, 0.502 and 0.311. The corresponding neural scores are 0.789, 0.485 and 0.262. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F404` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
