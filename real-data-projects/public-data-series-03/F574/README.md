# Cornelia Caragea (F574)

## Paper selection

[VerifyMatch: A Semi-Supervised Learning Paradigm for Natural Language Inference with Confidence-Aware MixUp](https://aclanthology.org/2024.emnlp-main.1076)

VerifyMatch studies semi-supervised inference with confidence-aware interpolation. It offers a clearer confidence-focused question than semantic tokenization and complements the earlier unlabeled-data work.

## Original experiments

Test text truncation robustness on generated labels and public SMS classification. It is an input-shift proxy for confidence behavior. The run does not implement MixUp, use entailment labels, or estimate semi-supervised NLP performance.

## Three tracker references

- [VerifyMatch: A Semi-Supervised Learning Paradigm for Natural Language Inference with Confidence-Aware MixUp](https://aclanthology.org/2024.emnlp-main.1076)
- [Learning to Infer from Unlabeled Data: A Semi-supervised Learning Approach for Robust Natural Language Inference](https://aclanthology.org/2022.findings-emnlp.351)
- [Semantic Tokenizer for Enhanced Natural Language Processing](https://doi.org/10.48550/arXiv.2304.12404)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/228/sms+spam+collection', 'notes': ['Retain the first half of tokens as a controlled truncation and deduplicate again', 'Exact-message deduplication, spam as positive class. This is a text classification proxy.'], 'rows': 5024, 'input_columns': 1024, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 3768, 'validation_rows': 0, 'test_rows': 1256, 'class_counts': {'negative': 4436, 'positive': 588}, 'train_class_counts': {'negative': 3327, 'positive': 441}, 'test_class_counts': {'negative': 1109, 'positive': 147}, 'target_range': [0.0, 1.0], 'sha256': {'uci-sms-228.zip': '1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.45 | 0.60085 | +33.52% |
| accuracy | 0.95462 | 0.96497 | +1.08% |
| precision | 1 | 0.87591 | -12.41% |
| recall | 0.61224 | 0.81633 | +33.33% |
| f1 | 0.75949 | 0.84507 | +11.27% |
| roc_auc | 0.97907 | 0.95217 | -2.75% |
| average_precision | 0.93078 | 0.8832 | -5.11% |
| brier | 0.036394 | 0.029749 | -18.26% |
| parameters | 1025 | 4.9536e+05 | |
| training_seconds | 0.15397 | 6.836 | |
| cpu_seconds | 0.15625 | 5.5781 | |
| batch_inference_seconds | 0.0078973 | 0.028917 | |
| rss_mib | 291.49 | 369.73 | |
| cumulative_process_peak_mib | 376.87 | 376.87 | |

Confusion matrices in TN/FP and FN/TP order: [[1109, 0], [57, 90]] to [[1092, 17], [27, 120]]. False positives changed by +17. False negatives changed by -30.

Training cost was 44.4 times the baseline in wall time.
The deep model improved on held-out F1 (0.7595 to 0.8451).
Train and held-out ROC_AUC were 0.9852 and 0.9791 for the baseline, and 0.9997 and 0.9522 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F574 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
