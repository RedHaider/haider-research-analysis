# Xiaojun Bi (F553)

## Paper selection

[Tap&Say: Touch Location-Informed Large Language Model for Multimodal Text Correction on Smartphones](https://doi.org/10.1145/3706598.3713376)

Tap&Say combines touch and language for correcting mobile text. It is closer to the input-efficiency question here than the two broader accessibility and text-interface items.

## Original experiments

Compare classifiers on simulated lexical patterns and SMS with message-length shift. This proxy tests text robustness under a changed length distribution. It contains neither touch coordinates nor accessibility or correction outcomes.

## Three tracker references

- [Enabling Uniform Computer Interaction Experience for Blind Users through Large Language Models](https://doi.org/10.1145/3663548.3675605)
- [Tap&Say: Touch Location-Informed Large Language Model for Multimodal Text Correction on Smartphones](https://doi.org/10.1145/3706598.3713376)
- [Ubiquitous Text Interaction](https://doi.org/10.1145/3027063.3027066)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/228/sms+spam+collection', 'notes': ['Length-shift split: train on shorter texts and test on longer texts', 'Exact-message deduplication, spam as positive class. This is a text classification proxy.'], 'rows': 5171, 'input_columns': 1024, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 3878, 'validation_rows': 0, 'test_rows': 1293, 'class_counts': {'negative': 4518, 'positive': 653}, 'train_class_counts': {'negative': 3683, 'positive': 195}, 'test_class_counts': {'negative': 835, 'positive': 458}, 'target_range': [0.0, 1.0], 'sha256': {'uci-sms-228.zip': '1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.2144 | 1.6197 | +33.37% |
| accuracy | 0.82289 | 0.93117 | +13.16% |
| precision | 0.99567 | 0.98939 | -0.63% |
| recall | 0.50218 | 0.81441 | +62.17% |
| f1 | 0.66763 | 0.89341 | +33.82% |
| roc_auc | 0.98767 | 0.97141 | -1.65% |
| average_precision | 0.98394 | 0.97025 | -1.39% |
| brier | 0.11638 | 0.065548 | -43.68% |
| parameters | 1025 | 4.9536e+05 | |
| training_seconds | 0.10685 | 15.488 | |
| cpu_seconds | 0.09375 | 7.5938 | |
| batch_inference_seconds | 0.0077125 | 0.038629 | |
| rss_mib | 294.98 | 371.2 | |
| cumulative_process_peak_mib | 382.86 | 382.86 | |

Confusion matrices in TN/FP and FN/TP order: [[834, 1], [228, 230]] to [[831, 4], [85, 373]]. False positives changed by +3. False negatives changed by -143.

Training cost was 144.9 times the baseline in wall time.
The deep model improved on held-out F1 (0.6676 to 0.8934).
Train and held-out ROC_AUC were 0.9937 and 0.9877 for the baseline, and 0.9999 and 0.9714 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F553 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
