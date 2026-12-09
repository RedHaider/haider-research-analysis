# Sungjin Im (F682)

## Paper selection

[Algorithms with Prediction Portfolios](https://proceedings.neurips.cc/paper_files/paper/2022/hash/7f9220f90cc85b0da693643add6618e6-Abstract-Conference.html)

The paper develops algorithms that take multiple predictions and adapt to an accurate one. Compared with the online state exploration and cardinality papers, it offers the clearest prediction-combination experiment.

## Original experiments

Select a convex mixture of logistic and residual network probabilities on a separate validation split using Brier score. Evaluate on generated labels and Wine assays. Fixed mixtures on these tabular datasets do not test online regret guarantees or adaptive switching.

## Three tracker references

- [Online State Exploration: Competitive Worst Case and Learning-Augmented Algorithms](https://doi.org/10.1007/978-3-031-43421-1_20)
- [Algorithms with Prediction Portfolios](https://papers.nips.cc/paper_files/paper/2022/hash/7f9220f90cc85b0da693643add6618e6-Abstract-Conference.html)
- [Efficient Algorithms for Cardinality Estimation and Conjunctive Query Evaluation With Simple Degree Constraints](https://doi.org/10.48550/arXiv.2504.02770)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html', 'notes': ['Wine class-0 prediction with chemical assays.'], 'rows': 178, 'input_columns': 13, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 103, 'validation_rows': 30, 'test_rows': 45, 'class_counts': {'negative': 119, 'positive': 59}, 'train_class_counts': {'negative': 69, 'positive': 34}, 'test_class_counts': {'negative': 30, 'positive': 15}, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.97778 | 1 | +2.27% |
| precision | 0.9375 | 1 | +6.67% |
| recall | 1 | 1 | +0.00% |
| f1 | 0.96774 | 1 | +3.33% |
| roc_auc | 1 | 1 | +0.00% |
| average_precision | 1 | 1 | +0.00% |
| brier | 0.013695 | 1.3162e-06 | -99.99% |
| parameters | 14 | 3.0126e+05 | |
| training_seconds | 0.030185 | 9.1565 | |
| cpu_seconds | 0.015625 | 4.1562 | |
| batch_inference_seconds | 0.0004412 | 0.0041114 | |
| rss_mib | 258.36 | 337.52 | |
| cumulative_process_peak_mib | 258.36 | 337.53 | |

Confusion matrices in TN/FP and FN/TP order: [[29, 1], [0, 15]] to [[30, 0], [0, 15]]. False positives changed by -1. False negatives changed by +0.

Training cost was 303.3 times the baseline in wall time.
The deep model improved on held-out F1 (0.9677 to 1.0000).
Train and held-out ROC_AUC were 1.0000 and 1.0000 for the baseline, and 1.0000 and 1.0000 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01, 'validation_selected_deep_weight': 1.0}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F682 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
