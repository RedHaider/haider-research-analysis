# Amrit Singh Bedi (F692)

## Paper selection

[Risk-Sensitive Kernel Learning](https://arxiv.org/abs/1902.06011)

The paper treats risk as a nonlinear function of expected loss and develops compositional kernel optimization. Of the three tracker entries, it gives a measurable risk objective without requiring a simulated control environment. The preference and subgoal papers are centered on reinforcement learning.

## Original experiments

Compare a residual network trained on equal weighting of mean and upper-quartile batch log loss with standard logistic regression. The two studies use generated data and Wisconsin diagnostic measurements. This comparison changes both loss and model capacity. The paper kernel optimizer and its guarantees are outside scope.

## Three tracker references

- [VARP: Reinforcement Learning from Vision-Language Model Feedback with Agent Regularized Preferences](https://doi.org/10.48550/arXiv.2503.13817)
- [Nonparametric Compositional Stochastic Optimization for Risk-Sensitive Kernel Learning](https://doi.org/10.1109/TSP.2020.3046464)
- [Hierarchical Preference Optimization: Learning to achieve goals via feasible subgoals prediction](https://doi.org/10.48550/arXiv.2411.00361)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html', 'notes': ['Wisconsin diagnostic cell-nucleus measurements, malignancy as the positive class.', 'Residual model uses mean and upper-quartile batch log loss'], 'rows': 569, 'input_columns': 30, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 426, 'validation_rows': 0, 'test_rows': 143, 'class_counts': {'negative': 357, 'positive': 212}, 'train_class_counts': {'negative': 267, 'positive': 159}, 'test_class_counts': {'negative': 90, 'positive': 53}, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.3107 | 0.86239 | +177.57% |
| accuracy | 0.96503 | 0.95804 | -0.72% |
| precision | 0.98 | 0.96078 | -1.96% |
| recall | 0.92453 | 0.92453 | +0.00% |
| f1 | 0.95146 | 0.94231 | -0.96% |
| roc_auc | 0.99623 | 0.98742 | -0.88% |
| average_precision | 0.9943 | 0.98464 | -0.97% |
| brier | 0.022441 | 0.038999 | +73.79% |
| parameters | 31 | 3.0451e+05 | |
| training_seconds | 0.013304 | 5.1155 | |
| cpu_seconds | 0.03125 | 4.9062 | |
| batch_inference_seconds | 0.0002552 | 0.023163 | |
| rss_mib | 258.27 | 336.84 | |
| cumulative_process_peak_mib | 258.27 | 337.25 | |

Confusion matrices in TN/FP and FN/TP order: [[89, 1], [4, 49]] to [[88, 2], [4, 49]]. False positives changed by +1. False negatives changed by +0.

Training cost was 384.5 times the baseline in wall time.
The deep model fell short on held-out F1 (0.9515 to 0.9423).
Train and held-out ROC_AUC were 0.9974 and 0.9962 for the baseline, and 0.9998 and 0.9874 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01, 'loss': 'equal mixture of mean BCE and worst 25% batch BCE'}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F692 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
