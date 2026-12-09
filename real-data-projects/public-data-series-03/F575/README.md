# Elena Zheleva (F575)

## Paper selection

[Causal representation learning from network data](https://doi.org/10.48550/arXiv.2509.01916)

The paper studies identifying causal representations from network data. I chose its representation and distribution-shift questions over the survey and repeated-outcomes paper.

## Original experiments

Benchmark associative prediction on generated labels and a calendar holdout of May and June shopper sessions. There are no network edges, controlled interventions, or causal effect estimates.

## Three tracker references

- [Causal Inference from Network Data](https://doi.org/10.1145/3447548.3470795)
- [Causal representation learning from network data](https://doi.org/10.48550/arXiv.2509.01916)
- [Heterogeneous Causal Discovery of Repeated Undesirable Health Outcomes](https://doi.org/10.48550/arXiv.2503.11477)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset', 'notes': ['Purchase is a public proxy label. Removed PageValues and duplicates; train-only one-hot vocabulary. Holdout: May and June sessions'], 'rows': 12205, 'input_columns': 68, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 8591, 'validation_rows': 0, 'test_rows': 3614, 'class_counts': {'negative': 10297, 'positive': 1908}, 'train_class_counts': {'negative': 7077, 'positive': 1514}, 'test_class_counts': {'negative': 3220, 'positive': 394}, 'target_range': [0.0, 1.0], 'sha256': {'online_shoppers_intention.csv': 'b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.2276 | 1.2375 | +0.80% |
| accuracy | 0.81046 | 0.84837 | +4.68% |
| precision | 0.112 | 0.19685 | +75.76% |
| recall | 0.1066 | 0.1269 | +19.05% |
| f1 | 0.10923 | 0.15432 | +41.28% |
| roc_auc | 0.63525 | 0.665 | +4.68% |
| average_precision | 0.1392 | 0.1682 | +20.84% |
| brier | 0.13397 | 0.11933 | -10.93% |
| parameters | 69 | 3.1181e+05 | |
| training_seconds | 0.048491 | 11.771 | |
| cpu_seconds | 0.046875 | 10.641 | |
| batch_inference_seconds | 0.0017074 | 0.051817 | |
| rss_mib | 274.75 | 351.02 | |
| cumulative_process_peak_mib | 286.23 | 351.02 | |

Confusion matrices in TN/FP and FN/TP order: [[2887, 333], [352, 42]] to [[3016, 204], [344, 50]]. False positives changed by -129. False negatives changed by -8.

Training cost was 242.7 times the baseline in wall time.
The deep model improved on held-out F1 (0.1092 to 0.1543).
Train and held-out ROC_AUC were 0.7491 and 0.6352 for the baseline, and 0.8695 and 0.6650 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F575 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
