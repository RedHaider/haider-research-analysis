# Kevin Moran (F696)

## Paper selection

[A Systematic Literature Review on the Use of Deep Learning in Software Engineering Research](https://doi.org/10.1145/3485275)

The review maps applications of deep learning in software engineering. I used it over the accessible-software paper and shorter directions article to motivate a reproducible baseline comparison and error analysis.

## Original experiments

Audit software-model behavior on a seeded missing-input stress test and public smartphone standing recognition with held-out people. Smartphone activity is a benchmark for the evaluation workflow. It does not represent defects, repository data or end-user accessibility.

## Three tracker references

- [A Systematic Literature Review on the Use of Deep Learning in Software Engineering Research](https://doi.org/10.1145/3485275)
- [Engineering Accessible Software](https://doi.org/10.1109/ICSME58846.2023.00079)
- [Deep Learning & Software Engineering: State of Research and Future Directions](https://arxiv.org/abs/2009.08525)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'notes': ['Published participant-disjoint split. Positive activity is standing', 'Simulated feature dropouts, replaced by train means and explicit indicators'], 'rows': 10299, 'input_columns': 1122, 'experiment_missing_cells': 693640, 'missing_cells_after_preprocessing': 0, 'train_rows': 7352, 'validation_rows': 0, 'test_rows': 2947, 'class_counts': {'negative': 8393, 'positive': 1906}, 'train_class_counts': {'negative': 5978, 'positive': 1374}, 'test_class_counts': {'negative': 2415, 'positive': 532}, 'target_range': [0.0, 1.0], 'sha256': {'uci-har-240.zip': '2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.2791 | 1.1454 | -10.45% |
| accuracy | 0.94469 | 0.95317 | +0.90% |
| precision | 0.80699 | 0.86481 | +7.17% |
| recall | 0.91165 | 0.87782 | -3.71% |
| f1 | 0.85613 | 0.87127 | +1.77% |
| roc_auc | 0.97957 | 0.97687 | -0.28% |
| average_precision | 0.89189 | 0.92416 | +3.62% |
| brier | 0.048608 | 0.043 | -11.54% |
| parameters | 1123 | 5.1418e+05 | |
| training_seconds | 0.55461 | 23.084 | |
| cpu_seconds | 0.875 | 38.266 | |
| batch_inference_seconds | 0.028615 | 0.099971 | |
| rss_mib | 314.63 | 399.54 | |
| cumulative_process_peak_mib | 491.61 | 491.61 | |

Confusion matrices in TN/FP and FN/TP order: [[2299, 116], [47, 485]] to [[2342, 73], [65, 467]]. False positives changed by -43. False negatives changed by +18.

Training cost was 41.6 times the baseline in wall time.
The deep model improved on held-out F1 (0.8561 to 0.8713).
Train and held-out ROC_AUC were 1.0000 and 0.9796 for the baseline, and 1.0000 and 0.9769 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F696 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
