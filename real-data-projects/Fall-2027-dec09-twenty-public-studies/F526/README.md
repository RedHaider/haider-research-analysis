# Speech recognition with a masked frequency band

Xiongye Xiao · F526

## Research connection

Hierarchical perception motivates a limited-view signal task. Detect the stop voice command with one frequency region masked equally for both arms. No multimodal or information-theoretic claim follows.

Selected reference — [Neuro-Inspired Information-Theoretic Hierarchical Perception for Multimodal Learning](https://openreview.net/forum?id=Z9AZsU1Tju)

Other papers listed in the tracker

- [Leveraging Reinforcement Learning and Large Language Models for Code Optimization](https://doi.org/10.48550/arXiv.2312.05657)
- [End-to-End Learning Framework for Solving Non-Markovian Optimal Control](https://openreview.net/forum?id=1k4dKH1XOz)

## Dataset and split

[Public data source](https://www.tensorflow.org/tutorials/audio/simple_audio)

4,400 examples and 320 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 2636 | 2317 / 319 |
| validation | 901 | 793 / 108 |
| test | 863 | 747 / 116 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.63968 | 0.78049 | +22.01% |
| precision | 0.60305 | 0.89888 | +49.05% |
| recall | 0.68103 | 0.68966 | +1.27% |
| accuracy | 0.89687 | 0.94786 | +5.68% |
| auroc | 0.90985 | 0.95462 | +4.92% |
| average_precision | 0.68953 | 0.86715 | +25.76% |
| brier | 0.10679 | 0.05835 | -45.36% |
| parameters | 321 | 1.2979e+05 | |
| training_seconds | 0.86979 | 28.166 | |
| cpu_seconds | 0.875 | 26.641 | |
| batch_inference_seconds | 0.0020647 | 0.19196 | |
| post_fit_rss_mib | 282.2 | 411.59 | |
| process_peak_mib | 291.86 | 412.69 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[695, 52], [37, 79]] to [[738, 9], [36, 80]]. The neural model changes false positives by -43 and false negatives by -1.
Validation-selected thresholds are 0.700 and 0.800.

Train, validation and test F1 for the baseline are 0.735, 0.658 and 0.640. The corresponding neural scores are 0.813, 0.758 and 0.780. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F526` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
