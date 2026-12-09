# Chinwe Ekenna (F634)

## Paper selection

[Transformer Based Approach for Sample Generation in Motion Planning](https://doi.org/10.1109/CASE56687.2023.10260470)

The motion-planning paper uses transformers to propose samples. It provides a clearer spatial-learning motivation than the penetration metric and fault-tolerant planning papers.

## Original experiments

Compare spatial models on generated oblique paths and noisy digit images. Geometry recognition is a proxy. No path search, feasibility or sample-generation efficiency is evaluated.

## Three tracker references

- [Approximate Penetration Volume for Efficient Motion Planning in Deformable Environments](https://doi.org/10.1109/MMAR65820.2025.11150916)
- [Transformer Based Approach for Sample Generation in Motion Planning](https://doi.org/10.1109/CASE56687.2023.10260470)
- [Minimal Path Violation Problem with Application to Fault Tolerant Motion Planning of Manipulators](https://doi.org/10.1109/IROS55552.2023.10342242)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html', 'notes': ['One-vs-rest digit target 7. Digit identity is a shape-recognition proxy when the paper studies a different modality.'], 'rows': 1797, 'input_columns': 64, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 1347, 'validation_rows': 0, 'test_rows': 450, 'class_counts': {'negative': 1618, 'positive': 179}, 'train_class_counts': {'negative': 1213, 'positive': 134}, 'test_class_counts': {'negative': 405, 'positive': 45}, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.074057 | 0.23607 | +218.77% |
| accuracy | 0.99778 | 0.98222 | -1.56% |
| precision | 1 | 0.87755 | -12.24% |
| recall | 0.97778 | 0.95556 | -2.27% |
| f1 | 0.98876 | 0.91489 | -7.47% |
| roc_auc | 1 | 0.99556 | -0.44% |
| average_precision | 1 | 0.94891 | -5.11% |
| brier | 0.0029191 | 0.016274 | +457.50% |
| parameters | 65 | 1.1595e+05 | |
| training_seconds | 0.0096404 | 7.4899 | |
| cpu_seconds | 0 | 4.0469 | |
| batch_inference_seconds | 0.00028818 | 0.053181 | |
| rss_mib | 262.41 | 352.21 | |
| cumulative_process_peak_mib | 262.41 | 352.29 | |

Confusion matrices in TN/FP and FN/TP order: [[405, 0], [1, 44]] to [[399, 6], [2, 43]]. False positives changed by +6. False negatives changed by +1.

Training cost was 776.9 times the baseline in wall time.
The deep model fell short on held-out F1 (0.9888 to 0.9149).
Train and held-out ROC_AUC were 0.9995 and 1.0000 for the baseline, and 0.9939 and 0.9956 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 4, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F634 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
