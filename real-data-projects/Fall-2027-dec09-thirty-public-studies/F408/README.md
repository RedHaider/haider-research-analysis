# Recognition of a debate-heavy topic in discussion archives

Shiri Dori-Hacohen · F408

## Research connection

The Web controversy paper motivates text classification. The newsgroup label denotes the discussion topic and has no controversy annotation.

Selected reference — [Automated Controversy Detection on the Web](https://ciir-publications.cs.umass.edu/getpdf.php?id=1173)

Other papers listed in the tracker

- [Detecting Controversy on the Web](https://ciir-publications.cs.umass.edu/pub/web/getpdf.php?id=1118)
- [Controversy Detection and Stance Analysis](https://ciir-publications.cs.umass.edu/getpdf.php?id=1202)

## Dataset and split

[Public data source](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset)

Remove headers, footers and quoted blocks. Normalize and deduplicate exact text across splits, fit TF-IDF on the training subset, and use the official dated test set. Topic and writing-style overlap can persist.

The prepared dataset contains 18,253 examples and 1,800 model inputs. The three partitions use 18,253 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 8446 | 8036 / 410 |
| validation | 2524 | 2402 / 122 |
| test | 7283 | 6929 / 354 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.48555 | 0.4122 | -15.11% |
| precision | 0.49704 | 0.32831 | -33.95% |
| recall | 0.47458 | 0.55367 | +16.67% |
| accuracy | 0.95112 | 0.92325 | -2.93% |
| auroc | 0.89941 | 0.89698 | -0.27% |
| average_precision | 0.44317 | 0.39745 | -10.32% |
| brier | 0.067348 | 0.19179 | +184.78% |
| parameters | 1801 | 4.96e+05 | |
| training_seconds | 2.2221 | 13.786 | |
| cpu_seconds | 2.1719 | 8.9062 | |
| batch_inference_seconds | 0.1019 | 0.20323 | |
| post_fit_rss_mib | 407.41 | 474.28 | |
| process_peak_mib | 582.39 | 582.39 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[6759, 170], [186, 168]] to [[6528, 401], [158, 196]]. The neural model changes false positives by +231 and false negatives by -28.
Validation-selected thresholds are 0.700 and 0.950.

Held-out F1 declined (0.4855 to 0.4122). The neural fit took 6.2 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.836, 0.667 and 0.486. The corresponding neural scores are 0.685, 0.542 and 0.412. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F408` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
