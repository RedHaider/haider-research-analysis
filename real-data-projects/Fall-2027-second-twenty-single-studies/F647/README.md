# Spatial recovery from sparse measurements

Duc Tran · F647

## Research connection

Reconstruct a withheld pixel after a seeded corruption mask. This is a public numeric imputation proxy. The study uses no biological sequences or gene-network inference.

Selected reference — [Single-cell RNA sequencing data imputation using similarity preserving network](https://doi.org/10.1109/KSE53942.2021.9648794)

Other papers listed in the tracker

- [A comprehensive survey of regulatory network inference methods using single cell RNA sequencing data](https://doi.org/10.1093/bib/bbaa190)
- [A robust and accurate single-cell data trajectory inference method using ensemble pseudotime](https://doi.org/10.1186/s12859-023-05179-2)

## Dataset and split

[Public data source](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

1,797 examples and 64 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 1077 | Continuous target |
| validation | 270 | Continuous target |
| test | 450 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 0.22558 | 0.23178 | +2.75% |
| rmse | 0.27578 | 0.28426 | +3.08% |
| r2 | 0.49275 | 0.46106 | -6.43% |
| parameters | 65 | 1.2979e+05 | |
| training_seconds | 0.0084225 | 7.9805 | |
| cpu_seconds | 0.015625 | 6.8125 | |
| batch_inference_seconds | 0.00010066 | 0.037419 | |
| post_fit_rss_mib | 260.64 | 349.67 | |
| process_peak_mib | 260.64 | 349.84 | |

Train, validation and test RMSE for the baseline are 0.262, 0.258 and 0.276. The corresponding neural scores are 0.272, 0.264 and 0.284. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F647` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
