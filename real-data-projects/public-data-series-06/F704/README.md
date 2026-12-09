# Liqiang Wang (F704)

## Paper selection

[Cross-System Software Log-based Anomaly Detection Using Meta-Learning](https://doi.org/10.1109/SANER64311.2025.00049)

The SANER study uses knowledge from related logging systems to improve anomaly detection. I chose it over graph recommendation and distance learning because a held-out source offers a clear generalization check.

## Original experiments

Classify one condition under simulated feature loss. The public benchmark holds out people and uses a smartphone activity class as a sensor proxy. The study does not evaluate application logs, anomaly prevalence, or meta-learning adaptation.

## Three tracker references

- [Cross-System Software Log-based Anomaly Detection Using Meta-Learning](https://doi.org/10.1109/SANER64311.2025.00049)
- [RVGCL: Towards robust recommendation via graph contrastive learning with variational inference](https://doi.org/10.1016/j.patcog.2025.112891)
- [Towards Improved Proxy-Based Deep Metric Learning via Data-Augmented Domain Adaptation](https://doi.org/10.1609/aaai.v38i13.29400)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'notes': ['Published participant-disjoint split. Positive activity is laying', 'Simulated feature dropouts, replaced by train means and explicit indicators'], 'rows': 10299, 'input_columns': 1122, 'experiment_missing_cells': 1385105, 'missing_cells_after_preprocessing': 0, 'train_rows': 7352, 'validation_rows': 0, 'test_rows': 2947, 'class_counts': {'negative': 8355, 'positive': 1944}, 'train_class_counts': {'negative': 5945, 'positive': 1407}, 'test_class_counts': {'negative': 2410, 'positive': 537}, 'target_range': [0.0, 1.0], 'sha256': {'uci-har-240.zip': '2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.99762 | 0.99525 | -0.24% |
| precision | 0.99812 | 0.99433 | -0.38% |
| recall | 0.98883 | 0.97952 | -0.94% |
| f1 | 0.99345 | 0.98687 | -0.66% |
| roc_auc | 0.99999 | 0.99974 | -0.03% |
| average_precision | 0.99995 | 0.99893 | -0.10% |
| brier | 0.0014631 | 0.0041651 | +184.67% |
| parameters | 1123 | 5.1418e+05 | |
| training_seconds | 0.22635 | 16.673 | |
| cpu_seconds | 0.375 | 22.469 | |
| batch_inference_seconds | 0.017628 | 0.084752 | |
| rss_mib | 314.14 | 398.89 | |
| cumulative_process_peak_mib | 490.89 | 490.89 | |

Confusion matrices in TN/FP and FN/TP order: [[2409, 1], [6, 531]] to [[2407, 3], [11, 526]]. False positives changed by +2. False negatives changed by +5.

Training cost was 73.7 times the baseline in wall time.
The deep model fell short on held-out F1 (0.9935 to 0.9869).
Train and held-out ROC_AUC were 1.0000 and 1.0000 for the baseline, and 1.0000 and 0.9997 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F704 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
