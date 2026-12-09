# Alberto Maria Segre (F607)

## Paper selection

[Post-discharge hospitalization risk](https://arxiv.org/abs/2407.00147)

The study uses ED history to identify elevated hospitalization risk after discharge. It fits the user's health analytics interests more directly than antibiotic prescribing norms or recurrent-model explainability. The paper combines logistic, naive Bayes and association-rule classifiers and considers 3-, 7- and 14-day outcomes.

## Original experiments

Compare nonlinear risk scoring with logistic regression on simulated risk and on Wisconsin diagnostic features. The real task uses malignancy as a methodological proxy. It does not estimate hospitalization, clinical safety, or decision utility.

## Three tracker references

- [Predicting Elevated Risk of Hospitalization Following Emergency Department Discharges](https://doi.org/10.48550/arXiv.2407.00147)
- [Identifying De Facto Prescription Norms in a Hospital Setting: A study with antibiotics](https://doi.org/10.1109/ICHI.2019.8904497)
- [AdaAX: Explaining Recurrent Neural Networks by Learning Automata with Adaptive States](https://doi.org/10.1145/3534678.3539356)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html', 'notes': ['Binary malignancy proxy using digitized cell-nucleus features. No discharge outcome is available on this dataset.'], 'rows': 569, 'input_columns': 30, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 426, 'test_rows': 143, 'class_counts': {'negative': 357, 'positive': 212}, 'train_class_counts': {'negative': 267, 'positive': 159}, 'test_class_counts': {'negative': 90, 'positive': 53}, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.96503 | 0.95804 | -0.72% |
| precision | 0.98 | 1 | +2.04% |
| recall | 0.92453 | 0.88679 | -4.08% |
| f1 | 0.95146 | 0.94 | -1.20% |
| roc_auc | 0.99623 | 0.96876 | -2.76% |
| average_precision | 0.9943 | 0.97026 | -2.42% |
| brier | 0.022441 | 0.041942 | +86.90% |
| parameters | 31 | 3.0451e+05 | |
| training_seconds | 0.0082814 | 8.7023 | |
| cpu_seconds | 0.015625 | 6.1406 | |
| batch_inference_seconds | 0.00023372 | 0.010857 | |
| rss_mib | 258.59 | 336.53 | |
| cumulative_process_peak_mib | 258.6 | 336.95 | |

Confusion matrices in TN/FP and FN/TP order: [[89, 1], [4, 49]] to [[90, 0], [6, 47]]. False positives changed by -1. False negatives changed by +2.

Training cost was 1050.8 times the baseline in wall time.
The deep model fell short on held-out F1 (0.9515 to 0.9400).
Train and held-out ROC_AUC were 0.9974 and 0.9962 for the baseline, and 0.9984 and 0.9688 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 18, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F607 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
