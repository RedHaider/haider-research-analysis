# School transfer for student outcome models

Joseph Cavanaugh · F406

## Research connection

Best-subset selection motivates evaluating model choice on a separate cohort. Compare predictive models on a held-out school and exclude intermediate grades.

Selected reference — [Best-subset model selection based on multitudinal assessments of likelihood improvements](https://doi.org/10.1080/02664763.2019.1645097)

Other papers listed in the tracker

- [Bootstrap Approximation of Model Selection Probabilities for Multimodel Inference Frameworks](https://doi.org/10.3390/e26070599)
- [Bayesian multiple comparisons and model selection](https://doi.org/10.1002/wics.1420)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/320/student+performance)

Train and validate at Gabriel Pereira. Test at Mousinho da Silveira. Drop school, intermediate grades, final grade and absences from the features. The test cohort has 46 students.

The prepared dataset contains 395 examples and 53 model inputs. The three partitions use 395 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 268 | 91 / 177 |
| validation | 81 | 22 / 59 |
| test | 46 | 17 / 29 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.75 | 0.77333 | +3.11% |
| precision | 0.68571 | 0.63043 | -8.06% |
| recall | 0.82759 | 1 | +20.83% |
| accuracy | 0.65217 | 0.63043 | -3.33% |
| auroc | 0.70385 | 0.68966 | -2.02% |
| average_precision | 0.80988 | 0.79471 | -1.87% |
| brier | 0.24075 | 0.27988 | +16.26% |
| parameters | 54 | 2.1648e+05 | |
| training_seconds | 0.039426 | 6.0722 | |
| cpu_seconds | 0.03125 | 3.2344 | |
| batch_inference_seconds | 0.00095544 | 0.0024232 | |
| post_fit_rss_mib | 264.69 | 338.33 | |
| process_peak_mib | 264.7 | 339.62 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[6, 11], [5, 24]] to [[0, 17], [0, 29]]. The neural model changes false positives by +6 and false negatives by -5.
Validation-selected thresholds are 0.250 and 0.050.

Held-out F1 improved (0.7500 to 0.7733). The neural fit took 154.0 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.822, 0.853 and 0.750. The corresponding neural scores are 0.799, 0.835 and 0.773. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F406` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.

## Additional comparator

Histogram gradient boosting used a validation-selected leaf budget (7, 15 or 31), native handling of missing data, and the same held-out rows. Full metrics and costs are in [tree-baseline.json](tree-baseline.json).

Held-out F1 was 0.7733 for the tree and 0.7733 for the neural model.
