# Regularized prediction of final mathematics grades

Patrick Breheny · F405

## Research connection

The regression visualization paper motivates examining nonlinear fit versus regularized regression. Hold out one school and exclude intermediate grades.

Selected reference — [Visualization of Regression Models Using visreg](https://doi.org/10.32614/RJ-2017-046)

Other papers listed in the tracker

- [Feature-specific inference for penalized regression using local false discovery rates](https://doi.org/10.1002/sim.9678)
- [Penalized Multimarker vs. Single-Marker Regression Methods for Genome-Wide Association Studies of Quantitative Traits](https://doi.org/10.1534/genetics.114.167817)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/320/student+performance)

Train and validate at Gabriel Pereira. Test at Mousinho da Silveira. Drop school, intermediate grades, final grade and absences from the features. The test cohort has 46 students.

The prepared dataset contains 395 examples and 53 model inputs. The three partitions use 395 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 268 | Continuous target |
| validation | 81 | Continuous target |
| test | 46 | Continuous target |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| mae | 3.4389 | 4.1153 | +19.67% |
| rmse | 4.4708 | 5.0234 | +12.36% |
| r2 | -0.13802 | -0.43675 | -216.43% |
| parameters | 54 | 2.1648e+05 | |
| training_seconds | 0.025903 | 12.386 | |
| cpu_seconds | 0.015625 | 4.0469 | |
| batch_inference_seconds | 0.00027774 | 0.0050401 | |
| post_fit_rss_mib | 265.47 | 338.73 | |
| process_peak_mib | 265.48 | 340.01 | |

Held-out RMSE declined (4.4708 to 5.0234). The neural fit took 478.2 times the baseline fit time.

Train, validation and test RMSE for the baseline are 3.965, 4.008 and 4.471. The corresponding neural scores are 4.292, 4.221 and 5.023. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F405` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out RMSE was 4.9779 for the tree and 5.0234 for the neural model.
