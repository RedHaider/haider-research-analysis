# Walking recognition with limited labels

Manfred Huber · F403

## Research connection

The wearable paper motivates label-efficient recognition. Use a small labeled subset and evaluate on disjoint participants, without claiming self-supervised pretraining.

Selected reference — [Label-Efficient Human Activity Recognition from Wearables via Self-Supervised Representation Learning](https://doi.org/10.1109/ICMLA66185.2025.00049)

Other papers listed in the tracker

- [Person Identification And Tinetti Score Prediction Using Balance Parameters : A Machine Learning Approach To Determine Fall Risk](https://doi.org/10.1145/3529190.3529223)
- [Comparison of the Strengths and Weaknesses of Machine Learning Algorithms and Feature Selection on KEGG Database Microbial Gene Pathway Annotation and Its Effects on Reconstructed Network Topology](https://doi.org/10.1089/cmb.2022.0370)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

Keep 70 positive and 350 negative training windows. Validate and test on separate participants using the release's feature vectors.

The prepared dataset contains 10,299 examples and 561 model inputs. The three partitions use 5,067 examples. The prepared matrix contained 461,537 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 420 | 350 / 70 |
| validation | 1700 | 1425 / 275 |
| test | 2947 | 2451 / 496 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.92996 | 0.9136 | -1.76% |
| precision | 0.8985 | 0.9002 | +0.19% |
| recall | 0.96371 | 0.92742 | -3.77% |
| accuracy | 0.97557 | 0.97048 | -0.52% |
| auroc | 0.99543 | 0.99451 | -0.09% |
| average_precision | 0.97464 | 0.97385 | -0.08% |
| brier | 0.02828 | 0.024032 | -15.02% |
| parameters | 562 | 2.9776e+05 | |
| training_seconds | 0.081047 | 28.748 | |
| cpu_seconds | 0.09375 | 4.6094 | |
| batch_inference_seconds | 0.015824 | 0.1803 | |
| post_fit_rss_mib | 273.61 | 351.58 | |
| process_peak_mib | 395.01 | 395.01 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[2397, 54], [18, 478]] to [[2400, 51], [36, 460]]. The neural model changes false positives by -3 and false negatives by +18.
Validation-selected thresholds are 0.800 and 0.650.

Held-out F1 declined (0.9300 to 0.9136). The neural fit took 354.7 times the baseline fit time.

Train, validation and test F1 for the baseline are 1.000, 0.898 and 0.930. The corresponding neural scores are 0.993, 0.907 and 0.914. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. A single split leaves uncertainty about repeatability and subgroup performance. Model size, architecture and training procedure differ together, so the scores cannot identify which factor caused the change.

## Reproduce

`python train.py F403` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
