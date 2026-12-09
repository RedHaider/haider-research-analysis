# Juan Pablo Hourcade (F610)

## Paper selection

[Child-computer interaction, ubiquitous technologies, and big data](https://doi.org/10.1145/3274572)

The position paper considers opportunities and ethical risks of ubiquitous data in child-computer interaction. Its measurement theme gives a tractable evaluation question compared with the other agenda and workshop entries.

## Original experiments

Compare linear and residual text classifiers on generated text and public SMS with a length-shift holdout. This is an audit of performance across message lengths. The public data contains no verified child age or interaction-design measurements.

## Three tracker references

- [Child-computer interaction, ubiquitous technologies, and big data](https://doi.org/10.1145/3274572)
- [Child-Computer Interaction SIG: Ubiquity and Big Data - A Changing Technology Landscape for Children](https://doi.org/10.1145/3170427.3185368)
- [Research in Child-Computer Interaction: Provocations and envisioning future directions](https://doi.org/10.1016/j.ijcci.2021.100374)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/228/sms+spam+collection', 'notes': ['Length-shift split: train on shorter texts and test on longer texts', 'Exact-message deduplication, spam as positive class. This is a text classification proxy.'], 'rows': 5171, 'input_columns': 1024, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 3878, 'validation_rows': 0, 'test_rows': 1293, 'class_counts': {'negative': 4518, 'positive': 653}, 'train_class_counts': {'negative': 3683, 'positive': 195}, 'test_class_counts': {'negative': 835, 'positive': 458}, 'target_range': [0.0, 1.0], 'sha256': {'uci-sms-228.zip': '1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.2144 | 1.7126 | +41.02% |
| accuracy | 0.82289 | 0.93735 | +13.91% |
| precision | 0.99567 | 0.99217 | -0.35% |
| recall | 0.50218 | 0.82969 | +65.22% |
| f1 | 0.66763 | 0.90369 | +35.36% |
| roc_auc | 0.98767 | 0.94756 | -4.06% |
| average_precision | 0.98394 | 0.95603 | -2.84% |
| brier | 0.11638 | 0.060519 | -48.00% |
| parameters | 1025 | 4.9536e+05 | |
| training_seconds | 0.0956 | 20.518 | |
| cpu_seconds | 0.078125 | 9.6406 | |
| batch_inference_seconds | 0.0069477 | 0.090343 | |
| rss_mib | 295.04 | 371.47 | |
| cumulative_process_peak_mib | 382.96 | 382.96 | |

Confusion matrices in TN/FP and FN/TP order: [[834, 1], [228, 230]] to [[832, 3], [78, 380]]. False positives changed by +2. False negatives changed by -150.

Training cost was 214.6 times the baseline in wall time.
The deep model improved on held-out F1 (0.6676 to 0.9037).
Train and held-out ROC_AUC were 0.9937 and 0.9877 for the baseline, and 0.9999 and 0.9476 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F610 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
