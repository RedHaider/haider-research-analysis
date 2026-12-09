# Venu Govindaraju (F622)

## Paper selection

[Knowledge Transfer Using Neural Network Based Approach for Handwritten Text Recognition](https://doi.org/10.1109/DAS.2018.75)

The handwriting paper studies transferring neural features for recognition. It provides a more direct benchmark for low-resolution characters than the general chart-data reference.

## Original experiments

Compare spatial CNN and linear features for synthetic patterns and digit-8 recognition. These are trained from scratch. This evaluates recognition and does not estimate transfer learning or full-text OCR performance.

## Three tracker references

- [From Scribbles to Text: A Novel Transformer-Based Recognition Model for Child Handwriting](https://doi.org/10.1007/978-3-032-04614-7_7)
- [Knowledge Transfer Using Neural Network Based Approach for Handwritten Text Recognition](https://doi.org/10.1109/DAS.2018.75)
- [CHART-Info 2024: A Dataset for Chart Analysis and Recognition](https://doi.org/10.1007/978-3-031-78495-8_19)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html', 'notes': ['One-vs-rest digit target 8. Digit identity is a shape-recognition proxy when the paper studies a different modality.'], 'rows': 1797, 'input_columns': 64, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 1347, 'validation_rows': 0, 'test_rows': 450, 'class_counts': {'negative': 1623, 'positive': 174}, 'train_class_counts': {'negative': 1217, 'positive': 130}, 'test_class_counts': {'negative': 406, 'positive': 44}, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.46105 | 0.65322 | +41.68% |
| accuracy | 0.96222 | 0.90222 | -6.24% |
| precision | 0.96552 | 0 | -100.00% |
| recall | 0.63636 | 0 | -100.00% |
| f1 | 0.76712 | 0 | -100.00% |
| roc_auc | 0.96395 | 0.94699 | -1.76% |
| average_precision | 0.85942 | 0.62626 | -27.13% |
| brier | 0.032151 | 0.064794 | +101.53% |
| parameters | 65 | 1.1595e+05 | |
| training_seconds | 0.010353 | 14.971 | |
| cpu_seconds | 0.015625 | 5.0781 | |
| batch_inference_seconds | 0.00021894 | 0.062004 | |
| rss_mib | 262.34 | 352.32 | |
| cumulative_process_peak_mib | 262.34 | 352.43 | |

Confusion matrices in TN/FP and FN/TP order: [[405, 1], [16, 28]] to [[406, 0], [44, 0]]. False positives changed by -1. False negatives changed by +28.
The deep model predicted zero positives at the fixed 0.5 threshold. F1 is zero at this operating point. Review ROC-AUC and average precision for ranking performance.

Training cost was 1446.0 times the baseline in wall time.
The deep model fell short on held-out F1 (0.7671 to 0.0000).
Train and held-out ROC_AUC were 0.9887 and 0.9639 for the baseline, and 0.9650 and 0.9470 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 4, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F622 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
