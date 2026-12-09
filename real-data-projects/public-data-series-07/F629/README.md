# Ramalingam Sridhar (F629)

## Paper selection

[Energy-efficient and reliable in-memory classifier for machine-learning applications](https://doi.org/10.1049/iet-cdt.2019.0040)

The in-memory classifier paper targets fewer memory interactions in inference. This focus offers a measurable computational trade-off compared with the router-allocation entry and overlaps with the other in-memory scheme.

## Original experiments

Train a residual classifier on generated and real gas-sensor features, including a later-batch holdout. Evaluate post-fit 4-bit weight rounding as a supplementary simulation. This does not measure physical memory traffic, actual compressed footprint or hardware energy.

## Three tracker references

- [Energy-efficient and reliable in-memory classifier for machine-learning applications](https://doi.org/10.1049/iet-cdt.2019.0040)
- [An Energy Efficient In-Memory Computing Machine Learning Classifier Scheme](https://doi.org/10.1109/VLSID.2019.00046)
- [Centralized Priority Management Allocation for Network-on-Chip Router](https://doi.org/10.1109/SOCC.2018.8618484)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset', 'notes': ['Train batches 1 to 8 and test batches 9 to 10. Class 3 versus other gases.'], 'rows': 13910, 'input_columns': 128, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 9840, 'validation_rows': 0, 'test_rows': 4070, 'class_counts': {'negative': 12269, 'positive': 1641}, 'train_class_counts': {'negative': 8899, 'positive': 941}, 'test_class_counts': {'negative': 3370, 'positive': 700}, 'target_range': [0.0, 1.0], 'sha256': {'gas-sensor-drift.zip': '91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.4125 | 0.88654 | -37.24% |
| accuracy | 0.92973 | 0.94349 | +1.48% |
| precision | 0.9976 | 0.83668 | -16.13% |
| recall | 0.59286 | 0.83429 | +40.72% |
| f1 | 0.74373 | 0.83548 | +12.34% |
| roc_auc | 0.94292 | 0.96339 | +2.17% |
| average_precision | 0.9269 | 0.91873 | -0.88% |
| brier | 0.059976 | 0.04876 | -18.70% |
| parameters | 129 | 3.2333e+05 | |
| training_seconds | 0.3092 | 15.053 | |
| cpu_seconds | 0.29688 | 13.438 | |
| batch_inference_seconds | 0.0059726 | 0.10021 | |
| rss_mib | 289.39 | 366.38 | |
| cumulative_process_peak_mib | 317.16 | 366.39 | |

Simulated signed 4-bit weight rounding: {'upper_quartile_log_loss': 0.8224885128106966, 'accuracy': 0.9479115479115479, 'precision': 0.8417366946778712, 'recall': 0.8585714285714285, 'f1': 0.8500707213578501, 'roc_auc': 0.9616080966511233, 'average_precision': 0.9205686473264603, 'brier': 0.04531700907716175, 'confusion_matrix': [[3257, 113], [99, 601]]}

Confusion matrices in TN/FP and FN/TP order: [[3369, 1], [285, 415]] to [[3256, 114], [116, 584]]. False positives changed by +113. False negatives changed by -169.

Training cost was 48.7 times the baseline in wall time.
The deep model improved on held-out F1 (0.7437 to 0.8355).
Train and held-out ROC_AUC were 0.9992 and 0.9429 for the baseline, and 0.9984 and 0.9634 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F629 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
