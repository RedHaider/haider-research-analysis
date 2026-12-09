# Shashank Sonkar (F701)

## Paper selection

[MalAlgoQA](https://aclanthology.org/2024.findings-emnlp.913/)

MalAlgoQA studies whether a model can reason under a specified mistaken procedure. I chose it over general causal explanation and code-assisted calculation because it makes input interventions central.

## Original experiments

Compare linear and residual classifiers on synthetic styles and public SMS after deterministic alternate-token deletion. This is a text-perturbation proxy. Neither causal reasoning nor pedagogical response quality is measured.

## Three tracker references

- [MalAlgoQA: Pedagogical Evaluation of Counterfactual Reasoning in Large Language Models and Implications for AI in Education](https://aclanthology.org/2024.findings-emnlp.913)
- [CLEAR-3K: Assessing Causal Explanatory Capabilities in Language Models](https://aclanthology.org/2026.findings-eacl.163/)
- [Code Soliloquies for Accurate Calculations in Large Language Models](https://doi.org/10.1145/3636555.3636889)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/228/sms+spam+collection', 'notes': ['Retain alternate tokens as a controlled deletion intervention and deduplicate again', 'Exact-message deduplication, spam as positive class. This is a text classification proxy.'], 'rows': 5113, 'input_columns': 1024, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 3834, 'validation_rows': 0, 'test_rows': 1279, 'class_counts': {'negative': 4501, 'positive': 612}, 'train_class_counts': {'negative': 3375, 'positive': 459}, 'test_class_counts': {'negative': 1126, 'positive': 153}, 'target_range': [0.0, 1.0], 'sha256': {'uci-sms-228.zip': '1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.49138 | 1.1422 | +132.45% |
| accuracy | 0.94292 | 0.957 | +1.49% |
| precision | 0.94444 | 0.85 | -10.00% |
| recall | 0.55556 | 0.77778 | +40.00% |
| f1 | 0.69959 | 0.81229 | +16.11% |
| roc_auc | 0.98017 | 0.93021 | -5.10% |
| average_precision | 0.91221 | 0.83113 | -8.89% |
| brier | 0.041154 | 0.041311 | +0.38% |
| parameters | 1025 | 4.9536e+05 | |
| training_seconds | 0.11912 | 9.2973 | |
| cpu_seconds | 0.14062 | 13.797 | |
| batch_inference_seconds | 0.0090512 | 0.021212 | |
| rss_mib | 294.31 | 373.27 | |
| cumulative_process_peak_mib | 381.05 | 381.05 | |

Confusion matrices in TN/FP and FN/TP order: [[1121, 5], [68, 85]] to [[1105, 21], [34, 119]]. False positives changed by +16. False negatives changed by -34.

Training cost was 78.1 times the baseline in wall time.
The deep model improved on held-out F1 (0.6996 to 0.8123).
Train and held-out ROC_AUC were 0.9905 and 0.9802 for the baseline, and 0.9999 and 0.9302 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F701 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
