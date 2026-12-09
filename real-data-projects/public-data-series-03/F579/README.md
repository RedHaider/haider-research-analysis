# Cem Yuksel (F579)

## Paper selection

[Hardware Adaptive High-Order Interpolation for Real-Time Graphics](https://doi.org/10.1111/cgf.14377)

The interpolation paper studies graphics interpolation adapted to hardware. Sampling quality is closer to this benchmark than knitting or polynomial root-finding.

## Original experiments

Test spatial recognition on synthetic patterns and noisy digits. The model is a proxy for tolerance to different spatial measurements. It does not implement the cited interpolation algorithm or benchmark graphics hardware.

## Three tracker references

- [Hardware Adaptive High-Order Interpolation for Real-Time Graphics](https://doi.org/10.1111/cgf.14377)
- [Visual knitting machine programming](https://doi.org/10.1145/3306346.3322995)
- [High-Performance Polynomial Root Finding for Graphics](https://doi.org/10.1145/3543865)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html', 'notes': ['One-vs-rest digit target 1. Digit identity is a shape-recognition proxy when the paper studies a different modality.'], 'rows': 1797, 'input_columns': 64, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 1347, 'validation_rows': 0, 'test_rows': 450, 'class_counts': {'negative': 1615, 'positive': 182}, 'train_class_counts': {'negative': 1211, 'positive': 136}, 'test_class_counts': {'negative': 404, 'positive': 46}, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.27034 | 0.078689 | -70.89% |
| accuracy | 0.97778 | 0.99778 | +2.05% |
| precision | 0.92857 | 1 | +7.69% |
| recall | 0.84783 | 0.97826 | +15.38% |
| f1 | 0.88636 | 0.98901 | +11.58% |
| roc_auc | 0.99322 | 0.99989 | +0.67% |
| average_precision | 0.95201 | 0.99909 | +4.95% |
| brier | 0.019502 | 0.0047048 | -75.88% |
| parameters | 65 | 1.1595e+05 | |
| training_seconds | 0.0115 | 4.4871 | |
| cpu_seconds | 0.015625 | 3.3281 | |
| batch_inference_seconds | 0.00029862 | 0.037522 | |
| rss_mib | 262.85 | 352.35 | |
| cumulative_process_peak_mib | 262.85 | 352.45 | |

Confusion matrices in TN/FP and FN/TP order: [[401, 3], [7, 39]] to [[404, 0], [1, 45]]. False positives changed by -3. False negatives changed by -6.

Training cost was 390.2 times the baseline in wall time.
The deep model improved on held-out F1 (0.8864 to 0.9890).
Train and held-out ROC_AUC were 0.9971 and 0.9932 for the baseline, and 0.9992 and 0.9999 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 5, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F579 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
