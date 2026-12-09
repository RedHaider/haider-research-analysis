# Hao Zheng (F706)

## Paper selection

[Prototype-Optimized Unsupervised Domain Adaptation for Sensor Drift Compensation](https://doi.org/10.1016/j.eswa.2024.125444)

The cited study addresses e-nose batch shift using prototype alignment and a dynamic encoder. Drift offers a more direct validation setting than the linked logic and IoT scheduling papers.

## Original experiments

Compare a residual classifier with logistic regression, including a chronological holdout on public gas-sensor batches 8 to 10. This measures out-of-time robustness. Neither arm adapts to target-batch data, so no conclusion about prototype alignment or unsupervised adaptation follows.

## Three tracker references

- [Quantified Differential Temporal Dynamic Logic for Verifying Properties of Distributed Hybrid Systems](https://doi.org/10.1007/978-3-642-35722-0_17)
- [Prototype-Optimized unsupervised domain adaptation via dynamic Transformer encoder for sensor drift compensation in electronic nose systems](https://doi.org/10.1016/j.eswa.2024.125444)
- [A design strategy for real-time IoT systems based on Petri net with multi-connection and multi-task](https://doi.org/10.1504/IJSNET.2023.134904)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset', 'notes': ['Original chronological batches 1 to 7 train, 8 to 10 test. Class 1 versus other gases.'], 'rows': 13910, 'input_columns': 128, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 9546, 'validation_rows': 0, 'test_rows': 4364, 'class_counts': {'negative': 11345, 'positive': 2565}, 'train_class_counts': {'negative': 7672, 'positive': 1874}, 'test_class_counts': {'negative': 3673, 'positive': 691}, 'target_range': [0.0, 1.0], 'sha256': {'gas-sensor-drift.zip': '91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.88451 | 0.77177 | -12.75% |
| precision | 0.61252 | 0.37469 | -38.83% |
| recall | 0.73661 | 0.65991 | -10.41% |
| f1 | 0.66886 | 0.47799 | -28.54% |
| roc_auc | 0.9247 | 0.81174 | -12.22% |
| average_precision | 0.74256 | 0.68107 | -8.28% |
| brier | 0.086531 | 0.19015 | +119.75% |
| parameters | 129 | 3.2333e+05 | |
| training_seconds | 0.20481 | 18.718 | |
| cpu_seconds | 0.25 | 31.703 | |
| batch_inference_seconds | 0.0047031 | 0.077337 | |
| rss_mib | 290.58 | 367.34 | |
| cumulative_process_peak_mib | 317.5 | 367.35 | |

Confusion matrices in TN/FP and FN/TP order: [[3351, 322], [182, 509]] to [[2912, 761], [235, 456]]. False positives changed by +439. False negatives changed by +53.

Training cost was 91.4 times the baseline in wall time.
The deep model fell short on held-out F1 (0.6689 to 0.4780).
Train and held-out ROC_AUC were 0.9999 and 0.9247 for the baseline, and 0.9999 and 0.8117 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F706 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
