# Gita Sukthankar (F702)

## Paper selection

[Learning a Generalizable Model of Team Conflict from Multiparty Dialogues](https://ial.eecs.ucf.edu/pdf/Sukthankar-IJSC2021.pdf)

The paper focuses on textual signals and generalization across dialogue contexts. This is easier to test with a documented holdout than the Q-learning and cross-role team-analysis papers.

## Original experiments

Compare linear and deep models using train-only TF-IDF on generated styles and an SMS spam benchmark split by message length. SMS category is a text-label proxy. Dialogue turns, conflict labels and collaboration context are absent.

## Three tracker references

- [Learning a Generalizable Model of Team Conflict from Multiparty Dialogues](https://doi.org/10.1142/S1793351X21400110)
- [Smart Sampling: Self-Attention and Bootstrapping for Improved Ensembled Q-Learning](https://doi.org/10.32473/flairs.37.1.135567)
- [EveryBOTy Counts: Examining Human-Machine Teams in Open Source Software Development](https://doi.org/10.1111/tops.12613)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/228/sms+spam+collection', 'notes': ['Length-shift split: train on shorter texts and test on longer texts', 'Exact-message deduplication, spam as positive class. This is a text classification proxy.'], 'rows': 5171, 'input_columns': 1024, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 3878, 'validation_rows': 0, 'test_rows': 1293, 'class_counts': {'negative': 4518, 'positive': 653}, 'train_class_counts': {'negative': 3683, 'positive': 195}, 'test_class_counts': {'negative': 835, 'positive': 458}, 'target_range': [0.0, 1.0], 'sha256': {'uci-sms-228.zip': '1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.82289 | 0.93117 | +13.16% |
| precision | 0.99567 | 0.992 | -0.37% |
| recall | 0.50218 | 0.81223 | +61.74% |
| f1 | 0.66763 | 0.89316 | +33.78% |
| roc_auc | 0.98767 | 0.968 | -1.99% |
| average_precision | 0.98394 | 0.96984 | -1.43% |
| brier | 0.11638 | 0.066448 | -42.90% |
| parameters | 1025 | 4.9536e+05 | |
| training_seconds | 0.1015 | 12.187 | |
| cpu_seconds | 0.125 | 19.188 | |
| batch_inference_seconds | 0.009166 | 0.062547 | |
| rss_mib | 294.89 | 372.45 | |
| cumulative_process_peak_mib | 382.61 | 382.61 | |

Confusion matrices in TN/FP and FN/TP order: [[834, 1], [228, 230]] to [[832, 3], [86, 372]]. False positives changed by +2. False negatives changed by -142.

Training cost was 120.1 times the baseline in wall time.
The deep model improved on held-out F1 (0.6676 to 0.8932).
Train and held-out ROC_AUC were 0.9937 and 0.9877 for the baseline, and 0.9999 and 0.9680 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F702 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
