# Arjun Mukherjee (F669)

## Paper selection

[Beyond Easy Wins: A Text Hardness-Aware Benchmark for LLM-generated Text Detection](https://doi.org/10.48550/arXiv.2507.15286)

The selected detector study investigates variation in task difficulty across examples. This offers a clearer robustness question than collocation mining or the related synthesized-phrase paper.

## Original experiments

Compare linear and nonlinear text classification under alternate-token deletion using public SMS. This stress test measures sensitivity to shorter inputs. It does not measure LLM authorship or hardness as defined in the paper.

## Three tracker references

- [ESPERANTO: Evaluating Synthesized Phrases to Enhance Robustness in AI Detection for Text Origination](https://doi.org/10.1145/3720553.3746665)
- [Beyond Easy Wins: A Text Hardness-Aware Benchmark for LLM-generated Text Detection](https://doi.org/10.48550/arXiv.2507.15286)
- [Mining the Web for Collocations: IR Models of Term Associations](https://doi.org/10.1007/978-3-319-75477-2_11)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/228/sms+spam+collection', 'notes': ['Retain alternate tokens as a controlled deletion intervention and deduplicate again', 'Exact-message deduplication, spam as positive class. This is a text classification proxy.'], 'rows': 5113, 'input_columns': 1024, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 3834, 'validation_rows': 0, 'test_rows': 1279, 'class_counts': {'negative': 4501, 'positive': 612}, 'train_class_counts': {'negative': 3375, 'positive': 459}, 'test_class_counts': {'negative': 1126, 'positive': 153}, 'target_range': [0.0, 1.0], 'sha256': {'uci-sms-228.zip': '1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.49138 | 0.93036 | +89.34% |
| accuracy | 0.94292 | 0.96013 | +1.82% |
| precision | 0.94444 | 0.86429 | -8.49% |
| recall | 0.55556 | 0.79085 | +42.35% |
| f1 | 0.69959 | 0.82594 | +18.06% |
| roc_auc | 0.98017 | 0.91965 | -6.17% |
| average_precision | 0.91221 | 0.84258 | -7.63% |
| brier | 0.041154 | 0.037375 | -9.18% |
| parameters | 1025 | 4.9536e+05 | |
| training_seconds | 0.15964 | 7.6677 | |
| cpu_seconds | 0.15625 | 6.6406 | |
| batch_inference_seconds | 0.014188 | 0.035172 | |
| rss_mib | 293.45 | 371.62 | |
| cumulative_process_peak_mib | 380.42 | 380.42 | |

Confusion matrices in TN/FP and FN/TP order: [[1121, 5], [68, 85]] to [[1107, 19], [32, 121]]. False positives changed by +14. False negatives changed by -36.

Training cost was 48.0 times the baseline in wall time.
The deep model improved on held-out F1 (0.6996 to 0.8259).
Train and held-out ROC_AUC were 0.9905 and 0.9802 for the baseline, and 0.9997 and 0.9196 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F669 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
