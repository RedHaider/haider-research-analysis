# Anna Fariha (F577)

## Paper selection

[Through the Data Management Lens: Experimental Analysis and Evaluation of Fair Classification](https://doi.org/10.1145/3514221.3517841)

The paper examines fair classification through choices in data preparation and evaluation. It offers a clearer evaluation axis than query intent or network wrangling.

## Original experiments

Benchmark purchase prediction before and after a population shift defined by visitor type. Visitors in the holdout are returning visitors. This does not measure protected attributes, discrimination, or fairness guarantees.

## Three tracker references

- [Through the Data Management Lens: Experimental Analysis and Evaluation of Fair Classification](https://doi.org/10.1145/3514221.3517841)
- [Example-driven semantic-similarity-aware query intent discovery: Empowering users to cross the SQL barrier through query by example](https://doi.org/10.1016/j.is.2026.102687)
- [WN-Wrangle: Wireless Network Data Wrangling Assistant](https://doi.org/10.48550/arXiv.2603.21310)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset', 'notes': ['Purchase is a public proxy label. Removed PageValues and duplicates; train-only one-hot vocabulary. Holdout: returning visitor sessions'], 'rows': 12205, 'input_columns': 68, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 1774, 'validation_rows': 0, 'test_rows': 10431, 'class_counts': {'negative': 10297, 'positive': 1908}, 'train_class_counts': {'negative': 1336, 'positive': 438}, 'test_class_counts': {'negative': 8961, 'positive': 1470}, 'target_range': [0.0, 1.0], 'sha256': {'online_shoppers_intention.csv': 'b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.4374 | 2.4822 | +72.69% |
| accuracy | 0.85045 | 0.81536 | -4.13% |
| precision | 0.33333 | 0.26735 | -19.80% |
| recall | 0.061224 | 0.17823 | +191.11% |
| f1 | 0.10345 | 0.21388 | +106.75% |
| roc_auc | 0.68875 | 0.64978 | -5.66% |
| average_precision | 0.24736 | 0.21903 | -11.45% |
| brier | 0.12038 | 0.14963 | +24.30% |
| parameters | 69 | 3.1181e+05 | |
| training_seconds | 0.010383 | 4.7875 | |
| cpu_seconds | 0 | 3.4531 | |
| batch_inference_seconds | 0.0055152 | 0.17675 | |
| rss_mib | 276.15 | 351.06 | |
| cumulative_process_peak_mib | 285.04 | 351.06 | |

Confusion matrices in TN/FP and FN/TP order: [[8781, 180], [1380, 90]] to [[8243, 718], [1208, 262]]. False positives changed by +538. False negatives changed by -172.

Training cost was 461.1 times the baseline in wall time.
The deep model improved on held-out F1 (0.1034 to 0.2139).
Train and held-out ROC_AUC were 0.7320 and 0.6887 for the baseline, and 0.9585 and 0.6498 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F577 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
