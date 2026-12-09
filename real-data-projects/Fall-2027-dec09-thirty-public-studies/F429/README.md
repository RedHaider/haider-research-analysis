# Transfer dominant forest-cover recognition across wilderness areas

Nianyi Li · F429

## Research connection

The forestry paper motivates testing ecological classifiers beyond their training geography. This uses cartographic data and does not measure tree health. Predict cover type 1. Train in areas 1 and 4, validate in area 3, and test in area 2. No area indicator enters the model.

Selected reference — [Artificial Intelligence for Climate Smart Forestry: A Forward Looking Vision](https://doi.org/10.1109/CogMI58952.2023.00011)

Other papers listed in the tracker

- [Automatic estimation of knee joint space narrowing by deep learning segmentation algorithms](https://doi.org/10.1117/12.2551377)
- [Unsupervised Moving Object Segmentation with Atmospheric Turbulence](https://doi.org/10.1007/978-3-031-72658-3_2)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/31/covertype)

Hold out a whole wilderness area in accordance with the protocol above.

The prepared dataset contains 581,012 examples and 50 model inputs. The three partitions use 15,400 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 9500 | 6167 / 3333 |
| validation | 2700 | 1763 / 937 |
| test | 3200 | 1242 / 1958 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.75704 | 0.74455 | -1.65% |
| precision | 0.61078 | 0.60863 | -0.35% |
| recall | 0.9954 | 0.95863 | -3.69% |
| accuracy | 0.60906 | 0.5975 | -1.90% |
| auroc | 0.48835 | 0.42201 | -13.58% |
| average_precision | 0.57793 | 0.556 | -3.79% |
| brier | 0.32056 | 0.34243 | +6.82% |
| parameters | 51 | 2.16e+05 | |
| training_seconds | 0.32437 | 25.673 | |
| cpu_seconds | 0.25 | 18.109 | |
| batch_inference_seconds | 0.0051985 | 0.084316 | |
| post_fit_rss_mib | 323.48 | 406.31 | |
| process_peak_mib | 699.45 | 699.45 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[0, 1242], [9, 1949]] to [[35, 1207], [81, 1877]]. The neural model changes false positives by -35 and false negatives by +72.
Validation-selected thresholds are 0.450 and 0.575.

Held-out F1 declined (0.7570 to 0.7445). The neural fit took 79.1 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.730, 0.668 and 0.757. The corresponding neural scores are 0.768, 0.647 and 0.745. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F429` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.6811 for the tree and 0.7445 for the neural model.
