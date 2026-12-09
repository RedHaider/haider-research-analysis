# Gas classification across chronological batches

Arun Ross · F572

## Research connection

Fit on early batches, tune on batch 7 and evaluate on batches 8–10. The held-out study compares prediction under batch drift. It does not implement distributed AutoML.

Selected reference — [ATM: A distributed, collaborative, scalable system for automated machine learning](https://doi.org/10.1109/BigData.2017.8257923)

Other papers listed in the tracker

- [Beyond Mortality: Advancements in Post-Mortem Iris Recognition through Data Collection and Computer-Aided Forensic Examination](https://doi.org/10.48550/arXiv.2603.26976)
- [Task-conditioned Ensemble of Expert Models for Continuous Learning](https://openaccess.thecvf.com/content/CVPR2025W/DG-EBF/html/Sharma_Task-conditioned_Ensemble_of_Expert_Models_for_Continuous_Learning_CVPRW_2025_paper.html)

## Dataset and split

[Public data source](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset)

13,910 examples and 128 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5933 | 4354 / 1579 |
| validation | 3613 | 2951 / 662 |
| test | 4364 | 3679 / 685 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.88504 | 0.86191 | -2.61% |
| precision | 0.96068 | 0.89731 | -6.60% |
| recall | 0.82044 | 0.8292 | +1.07% |
| accuracy | 0.96654 | 0.9583 | -0.85% |
| auroc | 0.93571 | 0.9471 | +1.22% |
| average_precision | 0.89658 | 0.90138 | +0.53% |
| brier | 0.047503 | 0.099185 | +108.80% |
| parameters | 129 | 2.2848e+05 | |
| training_seconds | 0.33717 | 13.117 | |
| cpu_seconds | 0.32812 | 6.6094 | |
| batch_inference_seconds | 0.003863 | 0.074119 | |
| post_fit_rss_mib | 271.71 | 342.29 | |
| process_peak_mib | 306.58 | 344.05 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[3656, 23], [123, 562]] to [[3614, 65], [117, 568]]. The neural model changes false positives by +42 and false negatives by -6.
Validation-selected thresholds are 0.600 and 0.950.

Train, validation and test F1 for the baseline are 0.995, 0.999 and 0.885. The corresponding neural scores are 0.993, 0.974 and 0.862. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F572` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
