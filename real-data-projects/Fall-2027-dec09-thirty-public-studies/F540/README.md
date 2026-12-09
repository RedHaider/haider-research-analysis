# House value regression across latitude bands

Naphtali Rishe · F540

## Research connection

Geographic boosting motivates spatial holdouts. This trains across the north and evaluates in the south, without implementing geographic boosting.

Selected reference — [Geographic Boosting Tree: Modeling Non-Stationary Spatial Data](https://doi.org/10.1109/ICMLA51294.2020.00190)

Other papers listed in the tracker

- [Clinico-genomic Decision Support System for Precision Diagnostics and Management](https://knowledge.amia.org/59310-amia-1.2741865/t005-1.2744350/f005-1.2744351/2245964-1.2745064/2247629-1.2745061)
- [Prediction of Cognitive Test Scores from Variable Length Multimodal Data in Alzheimer's Disease](https://doi.org/10.1007/s12559-023-10169-w)

## Dataset and split

[Public data source](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)

Use northern tracts for training, a middle latitude band for validation, and southern tracts for testing. Target units are $100,000.

The prepared dataset contains 20,640 examples and 8 model inputs. The three partitions use 20,640 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 6157 | Continuous target |
| validation | 2667 | Continuous target |
| test | 11816 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 0.60491 | 0.77989 | +28.93% |
| rmse | 0.77912 | 1.112 | +42.72% |
| r2 | 0.51991 | 0.022109 | -95.75% |
| parameters | 9 | 2.0928e+05 | |
| training_seconds | 0.01471 | 7.5921 | |
| cpu_seconds | 0 | 6.3438 | |
| batch_inference_seconds | 0.0010815 | 0.16786 | |
| post_fit_rss_mib | 263.56 | 338.2 | |
| process_peak_mib | 265.69 | 339.6 | |

Held-out RMSE declined (0.7791 to 1.1120). The neural fit took 516.1 times the baseline fit time.

Train, validation and test RMSE for the baseline are 0.683, 0.703 and 0.779. The corresponding neural scores are 0.514, 0.622 and 1.112. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F540` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out RMSE was 1.0385 for the tree and 1.1120 for the neural model.
