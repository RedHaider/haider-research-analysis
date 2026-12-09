# Image pattern classification with simulated blur

Toni Kazic · F658

## Research connection

Use public digit images to test visual features after blur. This is a morphology proxy and does not predict crop disease or segment lesions.

Selected reference — [HyperTopo-Adapters: Geometry- and Topology-Aware Segmentation of Leaf Lesions on Frozen Encoders](https://doi.org/10.48550/arXiv.2601.06067)

Other papers listed in the tracker

- [MaizeStandCounting (MaSC): Automated and Accurate Maize Stand Counting from UAV Imagery Using Image Processing and Deep Learning](https://doi.org/10.48550/arXiv.2510.07580)
- [Maize Seedling Detection Dataset (MSDD): A Curated High-Resolution RGB Dataset for Seedling Maize Detection and Benchmarking with YOLOv9, YOLO11, YOLOv12 and Faster-RCNN](https://doi.org/10.48550/arXiv.2509.15181)

## Dataset and split

[Public data source](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

1,797 examples and 64 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 1077 | 968 / 109 |
| validation | 270 | 243 / 27 |
| test | 450 | 405 / 45 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.94505 | 0.81319 | -13.95% |
| precision | 0.93478 | 0.80435 | -13.95% |
| recall | 0.95556 | 0.82222 | -13.95% |
| accuracy | 0.98889 | 0.96222 | -2.70% |
| auroc | 0.99824 | 0.99001 | -0.82% |
| average_precision | 0.98785 | 0.92442 | -6.42% |
| brier | 0.014907 | 0.031745 | +112.95% |
| parameters | 65 | 1.2979e+05 | |
| training_seconds | 0.025648 | 7.6197 | |
| cpu_seconds | 0.015625 | 6.6562 | |
| batch_inference_seconds | 0.00020066 | 0.042069 | |
| post_fit_rss_mib | 260.49 | 349.88 | |
| process_peak_mib | 260.49 | 350.05 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[402, 3], [2, 43]] to [[396, 9], [8, 37]]. The neural model changes false positives by +6 and false negatives by +6.
Validation-selected thresholds are 0.700 and 0.825.

Train, validation and test F1 for the baseline are 0.982, 1.000 and 0.945. The corresponding neural scores are 0.890, 0.929 and 0.813. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F658` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
