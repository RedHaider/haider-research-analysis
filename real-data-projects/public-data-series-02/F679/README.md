# Luca De Alfaro (F679)

## Paper selection

[Predicting the Quality of User Contributions via LSTMs](https://luca.dealfaro.com/papers/16/wikipedia_lstm.pdf)

The paper models contributions and user history to predict quality. I chose it over fake-news fusion and crowdsourced selection to study nonlinear classification on a transparent text benchmark.

## Original experiments

Compare linear and residual models using train-only TF-IDF on simulated writing styles and public SMS spam. Spam is a proxy target. The model uses text alone, and these runs do not test edit quality, user history or recurrent modeling.

## Three tracker references

- [Automatic Online Fake News Detection Combining Content and Social Signals](https://doi.org/10.23919/FRUCT.2018.8468301)
- [Predicting the quality of user contributions via LSTMs](https://doi.org/10.1145/2957792.2957811)
- [Online Top-K Selection in Crowdsourcing Environments](https://doi.org/10.1145/3379247.3379273)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/228/sms+spam+collection', 'notes': ['Exact-message deduplication, spam as positive class. This is a text classification proxy.'], 'rows': 5171, 'input_columns': 1024, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 3878, 'validation_rows': 0, 'test_rows': 1293, 'class_counts': {'negative': 4518, 'positive': 653}, 'train_class_counts': {'negative': 3388, 'positive': 490}, 'test_class_counts': {'negative': 1130, 'positive': 163}, 'target_range': [0.0, 1.0], 'sha256': {'uci-sms-228.zip': '1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.97216 | 0.98376 | +1.19% |
| precision | 0.98473 | 0.97973 | -0.51% |
| recall | 0.79141 | 0.88957 | +12.40% |
| f1 | 0.87755 | 0.93248 | +6.26% |
| roc_auc | 0.98779 | 0.9465 | -4.18% |
| average_precision | 0.95744 | 0.93597 | -2.24% |
| brier | 0.025693 | 0.016207 | -36.92% |
| parameters | 1025 | 4.9536e+05 | |
| training_seconds | 0.1018 | 12.594 | |
| cpu_seconds | 0.125 | 17.359 | |
| batch_inference_seconds | 0.0068044 | 0.060947 | |
| rss_mib | 298.05 | 372.04 | |
| cumulative_process_peak_mib | 385.78 | 385.78 | |

Confusion matrices in TN/FP and FN/TP order: [[1128, 2], [34, 129]] to [[1127, 3], [18, 145]]. False positives changed by +1. False negatives changed by -16.

Training cost was 123.7 times the baseline in wall time.
The deep model improved on held-out F1 (0.8776 to 0.9325).
Train and held-out ROC_AUC were 0.9963 and 0.9878 for the baseline, and 1.0000 and 0.9465 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F679 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
