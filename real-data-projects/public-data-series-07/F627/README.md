# Ifeoma Nwogu (F627)

## Paper selection

[Deep Learning Methods for Sign Language Translation](https://doi.org/10.1145/3477498)

The sign-language review surveys deep learning for gesture-to-language modeling. It offers a perception question better suited to a controlled visual study than the malware paper or sign-generation approach.

## Original experiments

Test image recognition with simulated shapes and partly obscured handwritten digits. Digits are only a shape proxy. The test does not involve signers, interpretation, temporal gestures, or translation.

## Three tracker references

- [Malware detection via API calls, topic models and machine learning](https://doi.org/10.1109/CoASE.2015.7294263)
- [Deep Learning Methods for Sign Language Translation](https://doi.org/10.1145/3477498)
- [SignNet: Single Channel Sign Generation using Metric Embedded Learning](https://doi.org/10.1109/FG57933.2023.10042711)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html', 'notes': ['One-vs-rest digit target 3. Digit identity is a shape-recognition proxy when the paper studies a different modality.'], 'rows': 1797, 'input_columns': 64, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 1347, 'validation_rows': 0, 'test_rows': 450, 'class_counts': {'negative': 1614, 'positive': 183}, 'train_class_counts': {'negative': 1210, 'positive': 137}, 'test_class_counts': {'negative': 404, 'positive': 46}, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.33258 | 0.59924 | +80.18% |
| accuracy | 0.97111 | 0.94 | -3.20% |
| precision | 0.90244 | 0.88 | -2.49% |
| recall | 0.80435 | 0.47826 | -40.54% |
| f1 | 0.85057 | 0.61972 | -27.14% |
| roc_auc | 0.98714 | 0.96163 | -2.58% |
| average_precision | 0.93013 | 0.76318 | -17.95% |
| brier | 0.023576 | 0.048888 | +107.36% |
| parameters | 65 | 1.1595e+05 | |
| training_seconds | 0.013739 | 5.8637 | |
| cpu_seconds | 0.015625 | 4.0781 | |
| batch_inference_seconds | 0.00038128 | 0.051375 | |
| rss_mib | 261.92 | 351.79 | |
| cumulative_process_peak_mib | 261.93 | 351.88 | |

Confusion matrices in TN/FP and FN/TP order: [[400, 4], [9, 37]] to [[401, 3], [24, 22]]. False positives changed by -1. False negatives changed by +15.

Training cost was 426.8 times the baseline in wall time.
The deep model fell short on held-out F1 (0.8506 to 0.6197).
Train and held-out ROC_AUC were 0.9804 and 0.9871 for the baseline, and 0.9633 and 0.9616 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 4, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F627 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
