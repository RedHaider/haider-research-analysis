# Visual category recognition with an occluded region

Ashok Samal · F445

## Research connection

FlowerPhenoNet motivates testing whether partial views suffice for visual recognition. This dataset substitutes clothing images for flower sequences.

Selected reference — [FlowerPhenoNet: Automated Flower Detection from Multi-View Image Sequences Using Deep Neural Networks for Temporal Plant Phenotyping Analysis](https://doi.org/10.3390/rs14246252)

Other papers listed in the tracker

- [Visual Growth Tracking for Automated Leaf Stage Monitoring Based on Image Sequence Analysis](https://doi.org/10.3390/rs13050961)
- [Label Distribution-Based Facial Attractiveness Computation by Deep Residual Learning](https://doi.org/10.1109/TMM.2017.2780762)

## Dataset and split

[Public data source](https://github.com/zalandoresearch/fashion-mnist)

Sample the official splits. Train and validate on separate subsets of the training release, and test on the official test release. Images are grayscale.

The prepared dataset contains 8,200 examples and 784 model inputs. The three partitions use 8,200 examples. The prepared matrix contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5100 | 4609 / 491 |
| validation | 1300 | 1169 / 131 |
| test | 1800 | 1622 / 178 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.96884 | 0.96552 | -0.34% |
| precision | 0.97714 | 0.98824 | +1.14% |
| recall | 0.96067 | 0.94382 | -1.75% |
| accuracy | 0.99389 | 0.99333 | -0.06% |
| auroc | 0.99419 | 0.9955 | +0.13% |
| average_precision | 0.98351 | 0.98344 | -0.01% |
| brier | 0.0056872 | 0.013658 | +140.16% |
| parameters | 785 | 1.2979e+05 | |
| training_seconds | 0.87203 | 42.241 | |
| cpu_seconds | 0.85938 | 39.75 | |
| batch_inference_seconds | 0.011999 | 0.39587 | |
| post_fit_rss_mib | 292.77 | 406.59 | |
| process_peak_mib | 385.41 | 410.48 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1618, 4], [7, 171]] to [[1620, 2], [10, 168]]. The neural model changes false positives by -2 and false negatives by +3.
Validation-selected thresholds are 0.550 and 0.825.

Held-out F1 declined (0.9688 to 0.9655). The neural fit took 48.4 times the baseline fit time.

Train, validation and test F1 for the baseline are 1.000, 0.955 and 0.969. The corresponding neural scores are 0.958, 0.954 and 0.966. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F445` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
