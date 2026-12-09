# Aditya Bhaskara (F576)

## Paper selection

[Learning-based Techniques for Transmitter Localization: A Case Study on Model Robustness](https://doi.org/10.1109/SECON58729.2023.10287483)

The localization study compares learning under different conditions and tests model robustness. It makes measurement shift more explicit than the limited-data or bandit papers.

## Original experiments

Compare baselines on simulated feature vectors and later batches of measured gas sensor data. Gas labels proxy a distinction under sensor shift. This does not infer transmitter location or simulate a radio channel.

## Three tracker references

- [Learning-based Techniques for Transmitter Localization: A Case Study on Model Robustness](https://doi.org/10.1109/SECON58729.2023.10287483)
- [Deep Learning-based Localization in Limited Data Regimes](https://doi.org/10.1145/3522783.3529529)
- [Online Learning and Bandits with Queried Hints](https://doi.org/10.4230/LIPIcs.ITCS.2023.16)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset', 'notes': ['Train batches 1 to 8 and test batches 9 to 10. Class 4 versus other gases.'], 'rows': 13910, 'input_columns': 128, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 9840, 'validation_rows': 0, 'test_rows': 4070, 'class_counts': {'negative': 11974, 'positive': 1936}, 'train_class_counts': {'negative': 8579, 'positive': 1261}, 'test_class_counts': {'negative': 3395, 'positive': 675}, 'target_range': [0.0, 1.0], 'sha256': {'gas-sensor-drift.zip': '91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.8448 | 3.8607 | +109.27% |
| accuracy | 0.84029 | 0.81794 | -2.66% |
| precision | 0.54266 | 0.44291 | -18.38% |
| recall | 0.23556 | 0.37926 | +61.01% |
| f1 | 0.32851 | 0.40862 | +24.38% |
| roc_auc | 0.74728 | 0.75371 | +0.86% |
| average_precision | 0.41072 | 0.36408 | -11.36% |
| brier | 0.12975 | 0.16532 | +27.42% |
| parameters | 129 | 3.2333e+05 | |
| training_seconds | 0.39664 | 13.441 | |
| cpu_seconds | 0.40625 | 12.578 | |
| batch_inference_seconds | 0.0037945 | 0.082843 | |
| rss_mib | 290.23 | 367.97 | |
| cumulative_process_peak_mib | 317.95 | 367.98 | |

Simulated signed 4-bit weight rounding: {'upper_quartile_log_loss': 3.8297592794348536, 'accuracy': 0.8110565110565111, 'precision': 0.41454545454545455, 'recall': 0.3377777777777778, 'f1': 0.3722448979591837, 'roc_auc': 0.7566000109092892, 'average_precision': 0.3653708526310669, 'brier': 0.16973553442094388, 'confusion_matrix': [[3073, 322], [447, 228]]}

Confusion matrices in TN/FP and FN/TP order: [[3261, 134], [516, 159]] to [[3073, 322], [419, 256]]. False positives changed by +188. False negatives changed by -97.

Training cost was 33.9 times the baseline in wall time.
The deep model improved on held-out F1 (0.3285 to 0.4086).
Train and held-out ROC_AUC were 0.9991 and 0.7473 for the baseline, and 1.0000 and 0.7537 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F576 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
