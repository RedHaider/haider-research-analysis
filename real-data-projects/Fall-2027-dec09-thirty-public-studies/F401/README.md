# Session conversion ranking

Gautam Das · F401

## Research connection

The interaction-mining paper motivates ranking by observed behavior. This predicts e-commerce conversion from session aggregates instead of ranking product features.

Selected reference — [Ranking item features by mining online user-item interactions](https://doi.org/10.1109/ICDE.2014.6816673)

Other papers listed in the tracker

- [Principled Optimization Frameworks for Query Reformulation of Database Queries](https://doi.org/10.1145/2795218.2795227)
- [Exploration and Mining of Web Repositories](https://comad.in/comad2014/Proceedings/Tutorial3.pdf)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)

Drop PageValues, deduplicate exact rows, and hold out returning visitors. This is a visitor-type shift evaluation, without individual shopper IDs.

The prepared dataset contains 12,205 examples and 56 model inputs. The three partitions use 12,205 examples. The prepared matrix contained 11,745 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 1383 | 1042 / 341 |
| validation | 391 | 294 / 97 |
| test | 10431 | 8961 / 1470 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.30628 | 0.31607 | +3.20% |
| precision | 0.23447 | 0.20119 | -14.19% |
| recall | 0.4415 | 0.73673 | +66.87% |
| accuracy | 0.71815 | 0.55067 | -23.32% |
| auroc | 0.67596 | 0.67445 | -0.22% |
| average_precision | 0.24266 | 0.22471 | -7.40% |
| brier | 0.20796 | 0.22091 | +6.23% |
| parameters | 57 | 2.1696e+05 | |
| training_seconds | 0.053327 | 31.532 | |
| cpu_seconds | 0.03125 | 5.2344 | |
| batch_inference_seconds | 0.0073452 | 0.25481 | |
| post_fit_rss_mib | 272.11 | 342.89 | |
| process_peak_mib | 279.56 | 343.36 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[6842, 2119], [821, 649]] to [[4661, 4300], [387, 1083]]. The neural model changes false positives by +2181 and false negatives by -434.
Validation-selected thresholds are 0.550 and 0.300.

Held-out F1 improved (0.3063 to 0.3161). The neural fit took 591.3 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.479, 0.498 and 0.306. The corresponding neural scores are 0.560, 0.443 and 0.316. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F401` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
