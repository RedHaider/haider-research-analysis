# Amin Alipour (F662)

## Paper selection

[Calibration and Correctness of Language Models for Code](https://arxiv.org/abs/2402.02047)

The paper evaluates whether confidence tracks code correctness. This is more directly measurable than the listed language-accessibility and student-behavior papers.

## Original experiments

Compare probability quality with Brier score on synthetic labels and Wine assay classification. This tests model confidence on a proxy. Brier includes discrimination and calibration components, and the small test set cannot establish reliability under deployment shift.

## Three tracker references

- [Calibration and Correctness of Language Models for Code](https://doi.org/10.1109/ICSE55347.2025.00040)
- [Breaking the Programming Language Barrier: Multilingual Prompting to Empower Non-Native English Learners](https://doi.org/10.1145/3716640.3716649)
- [Web vs. LLMs: An Empirical Study of Learning Behaviors of CS2 Students](https://doi.org/10.48550/arXiv.2501.11935)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html', 'notes': ['Class-0 probability calibration proxy using chemical assays. No code-generation labels.'], 'rows': 178, 'input_columns': 13, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 133, 'test_rows': 45, 'class_counts': {'negative': 119, 'positive': 59}, 'train_class_counts': {'negative': 89, 'positive': 44}, 'test_class_counts': {'negative': 30, 'positive': 15}, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.97778 | 0.97778 | +0.00% |
| precision | 0.9375 | 0.9375 | +0.00% |
| recall | 1 | 1 | +0.00% |
| f1 | 0.96774 | 0.96774 | +0.00% |
| roc_auc | 1 | 1 | +0.00% |
| average_precision | 1 | 1 | +0.00% |
| brier | 0.01135 | 0.014668 | +29.23% |
| parameters | 14 | 3.0125e+05 | |
| training_seconds | 0.0083001 | 3.8791 | |
| cpu_seconds | 0 | 3.0781 | |
| batch_inference_seconds | 0.00019922 | 0.0012909 | |
| rss_mib | 258.01 | 335.43 | |
| cumulative_process_peak_mib | 258.01 | 335.43 | |

Confusion matrices in TN/FP and FN/TP order: [[29, 1], [0, 15]] to [[29, 1], [0, 15]]. False positives changed by +0. False negatives changed by +0.

Training cost was 467.4 times the baseline in wall time.
The deep model tied on held-out F1 (0.9677 to 0.9677).
Train and held-out ROC_AUC were 1.0000 and 1.0000 for the baseline, and 1.0000 and 1.0000 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 18, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F662 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
