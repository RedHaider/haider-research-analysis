# Kenneth Joseph (F624)

## Paper selection

[A Computational Social Science Approach to Understanding Predictors of Chafee Service Receipt](https://arxiv.org/abs/2111.14901)

The Chafee analysis identifies predictors of service receipt and highlights a small set of informative factors. Its evaluation question is more directly testable than the conceptual chapter or network-centrality paper.

## Original experiments

Benchmark outcomes under an observed weekend shift using shopper conversion data and generated labels. Purchases are a separate public proxy. No youth records, service outcomes, fairness claims, or assistance decisions are involved.

## Three tracker references

- [Computational Models for Social Good: Beyond Bias and Representation](https://doi.org/10.1007/978-3-031-17114-7_25)
- [Scalable computational techniques for centrality metrics on temporally detailed social network](https://doi.org/10.1007/s10994-016-5583-7)
- [A Computational Social Science Approach to Understanding Predictors of Chafee Service Receipt](https://arxiv.org/abs/2111.14901)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset', 'notes': ['Purchase is a public proxy label. Removed PageValues and duplicates; train-only one-hot vocabulary. Holdout: weekend sessions'], 'rows': 12205, 'input_columns': 72, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 9346, 'validation_rows': 0, 'test_rows': 2859, 'class_counts': {'negative': 10297, 'positive': 1908}, 'train_class_counts': {'negative': 7937, 'positive': 1409}, 'test_class_counts': {'negative': 2360, 'positive': 499}, 'target_range': [0.0, 1.0], 'sha256': {'online_shoppers_intention.csv': 'b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.2823 | 1.5121 | +17.92% |
| accuracy | 0.82057 | 0.81637 | -0.51% |
| precision | 0.36 | 0.3587 | -0.36% |
| recall | 0.036072 | 0.066132 | +83.33% |
| f1 | 0.065574 | 0.11168 | +70.30% |
| roc_auc | 0.72229 | 0.70762 | -2.03% |
| average_precision | 0.31588 | 0.29474 | -6.69% |
| brier | 0.13273 | 0.13997 | +5.45% |
| parameters | 73 | 3.1258e+05 | |
| training_seconds | 0.052909 | 14.134 | |
| cpu_seconds | 0.046875 | 12.922 | |
| batch_inference_seconds | 0.0023932 | 0.071362 | |
| rss_mib | 275.34 | 350.96 | |
| cumulative_process_peak_mib | 288.34 | 350.96 | |

Confusion matrices in TN/FP and FN/TP order: [[2328, 32], [481, 18]] to [[2301, 59], [466, 33]]. False positives changed by +27. False negatives changed by -15.

Training cost was 267.1 times the baseline in wall time.
The deep model improved on held-out F1 (0.0656 to 0.1117).
Train and held-out ROC_AUC were 0.7642 and 0.7223 for the baseline, and 0.8626 and 0.7076 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F624 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
