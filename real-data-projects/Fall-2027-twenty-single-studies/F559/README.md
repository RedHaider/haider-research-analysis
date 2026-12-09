# Purchase prediction across visitor types

Mark Zhao · F559

## Research connection

Remove PageValues and deduplicate sessions. Use non-returning visitors to train and validate, and reserve returning visitors. This tests representation under a population change, with input preparation timed separately. It does not measure training-pipeline throughput improvements.

Selected reference — [cedar: Optimized and Unified Machine Learning Input Data Pipelines](https://www.vldb.org/pvldb/vol18/p488-zhao.pdf)

Other papers listed in the tracker

- [RecD: Deduplication for End-to-End Deep Learning Recommendation Model Training Infrastructure](https://proceedings.mlsys.org/paper_files/paper/2023/hash/f9b15fec25182f2d70af68a39546d60e-Abstract-mlsys2023.html)
- [Understanding data storage and ingestion for large-scale deep recommendation model training: industrial product](https://doi.org/10.1145/3470496.3533044)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)

12,205 examples and 56 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 1383 | 1042 / 341 |
| validation | 391 | 294 / 97 |
| test | 10431 | 8961 / 1470 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.31348 | 0.33053 | +5.44% |
| precision | 0.24022 | 0.21809 | -9.21% |
| recall | 0.45102 | 0.68231 | +51.28% |
| accuracy | 0.7216 | 0.61049 | -15.40% |
| auroc | 0.68384 | 0.68801 | +0.61% |
| average_precision | 0.24505 | 0.23806 | -2.85% |
| brier | 0.20501 | 0.2404 | +17.26% |
| parameters | 57 | 2.1696e+05 | |
| training_seconds | 0.076383 | 6.0606 | |
| cpu_seconds | 0.078125 | 4.4531 | |
| batch_inference_seconds | 0.010496 | 0.31454 | |
| post_fit_rss_mib | 269.18 | 338.04 | |
| process_peak_mib | 276.63 | 341.03 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[6864, 2097], [807, 663]] to [[5365, 3596], [467, 1003]]. The neural model changes false positives by +1499 and false negatives by -340.
Validation-selected thresholds are 0.550 and 0.500.

Train, validation and test F1 for the baseline are 0.484, 0.489 and 0.313. The corresponding neural scores are 0.517, 0.440 and 0.331. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F559` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
