# Funda Durupinar (F648)

## Paper selection

[Perception of Human Motion Similarity Based on Laban Movement Analysis](https://doi.org/10.1145/3474451.3476241)

The Laban study evaluates perception of movement similarity. This motivates a held-out-person motion task more directly than virtual crowd reactions or personality inference.

## Original experiments

Compare nonlinear and linear models on simulated sensor observations and a smartphone activity target in subject-separated data. It does not infer personality or reproduce Laban scoring.

## Three tracker references

- [Human Movement Personality Detection Parameters](https://doi.org/10.1109/SIU61531.2024.10601008)
- [Assessing Human Reactions in a Virtual Crowd Based on Crowd Disposition, Perceived Agency, and User Traits](https://doi.org/10.1145/3658670)
- [Perception of Human Motion Similarity Based on Laban Movement Analysis](https://doi.org/10.1145/3474451.3476241)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'notes': ['Published participant-disjoint split. Positive activity is 4', 'Simulated feature dropouts, replaced by train means and explicit indicators'], 'rows': 10299, 'input_columns': 1122, 'experiment_missing_cells': 1072476, 'missing_cells_after_preprocessing': 0, 'train_rows': 7352, 'validation_rows': 0, 'test_rows': 2947, 'class_counts': {'negative': 8522, 'positive': 1777}, 'train_class_counts': {'negative': 6066, 'positive': 1286}, 'test_class_counts': {'negative': 2456, 'positive': 491}, 'target_range': [0.0, 1.0], 'sha256': {'uci-har-240.zip': '2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.3831 | 1.156 | -16.42% |
| accuracy | 0.93485 | 0.92806 | -0.73% |
| precision | 0.82289 | 0.75045 | -8.80% |
| recall | 0.77597 | 0.85132 | +9.71% |
| f1 | 0.79874 | 0.79771 | -0.13% |
| roc_auc | 0.96578 | 0.97203 | +0.65% |
| average_precision | 0.86484 | 0.87849 | +1.58% |
| brier | 0.055746 | 0.061865 | +10.98% |
| parameters | 1123 | 5.1418e+05 | |
| training_seconds | 0.96184 | 13.231 | |
| cpu_seconds | 0.96875 | 11.875 | |
| batch_inference_seconds | 0.023762 | 0.09474 | |
| rss_mib | 314.27 | 398.11 | |
| cumulative_process_peak_mib | 491.47 | 491.47 | |

Confusion matrices in TN/FP and FN/TP order: [[2374, 82], [110, 381]] to [[2317, 139], [73, 418]]. False positives changed by +57. False negatives changed by -37.

Training cost was 13.8 times the baseline in wall time.
The deep model fell short on held-out F1 (0.7987 to 0.7977).
Train and held-out ROC_AUC were 1.0000 and 0.9658 for the baseline, and 0.9996 and 0.9720 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F648 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
