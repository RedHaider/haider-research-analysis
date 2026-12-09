# CT organ recognition under test-time noise

Derek Aguiar · F407

## Research connection

The MRI paper motivates medical image analysis under imperfect acquisition. This is organ recognition on 2D CT crops and has no lesion annotations or MRI inputs.

Selected reference — [Graph-based multi-modal MRI analysis with probabilistic attention for stroke lesion detection](https://doi.org/10.1016/j.neucom.2025.131620)

Other papers listed in the tracker

- [Case-level prediction of motion outcomes in civil litigation](https://doi.org/10.1145/3462757.3466101)
- [Bayesian reconstruction and differential testing of excised introns](https://doi.org/10.1093/bioinformatics/btaf646)

## Dataset and split

[Public data source](https://medmnist.com/)

Use release train, validation and test partitions. Sample within each partition, scale pixels to [0, 1], and average RGB channels where present. This is a benchmark split without external-site validation.

The prepared dataset contains 9,900 examples and 784 model inputs. The three partitions use 9,900 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 6200 | 5856 / 344 |
| validation | 1500 | 1420 / 80 |
| test | 2200 | 2075 / 125 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.16749 | 0.58011 | +246.36% |
| precision | 0.095506 | 0.44304 | +363.89% |
| recall | 0.68 | 0.84 | +23.53% |
| accuracy | 0.61591 | 0.93091 | +51.14% |
| auroc | 0.66966 | 0.96379 | +43.92% |
| average_precision | 0.087416 | 0.80565 | +821.63% |
| brier | 0.20437 | 0.060096 | -70.59% |
| parameters | 785 | 1.2979e+05 | |
| training_seconds | 7.9669 | 183.15 | |
| cpu_seconds | 7.1406 | 169.02 | |
| batch_inference_seconds | 0.015327 | 1.3487 | |
| post_fit_rss_mib | 291.55 | 449.24 | |
| process_peak_mib | 404.07 | 498.07 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1270, 805], [40, 85]] to [[1943, 132], [20, 105]]. The neural model changes false positives by -673 and false negatives by -20.
Validation-selected thresholds are 0.350 and 0.600.

Held-out F1 improved (0.1675 to 0.5801). The neural fit took 23.0 times the baseline fit time.

Train, validation and test F1 for the baseline are 0.295, 0.206 and 0.167. The corresponding neural scores are 0.755, 0.948 and 0.580. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F407` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
