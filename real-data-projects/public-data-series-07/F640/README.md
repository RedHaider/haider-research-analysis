# Yu Cao (F640)

## Paper selection

[Detection of ADHD from ECG Signals via Deep Learning-Based Feature Extraction](https://doi.org/10.1007/978-3-031-95838-0_23)

The ECG paper studies learned ECG features. Its modality directly matches the public companion and has a clearer evaluation link than style transfer or compiler design.

## Original experiments

Run residual and logistic models on synthetic signals and linked PTB-XL features. The public outcome is recognition of the NORM code on patient-disjoint folds. It does not estimate ADHD or establish clinical diagnostic utility.

## Three tracker references

- [Detection of ADHD from ECG Signals via Deep Learning-Based Feature Extraction](https://doi.org/10.1007/978-3-031-95838-0_23)
- [HDMA-CGAN: Advancing Image Style Transfer with Deep Learning](https://doi.org/10.1142/S0218001424520190)
- [DeepDSL: A Compilation-based Domain-Specific Language for Deep Learning](https://openreview.net/forum?id=Bks8cPcxe)

## Related real data

Dataset audit: {'source': 'https://physionet.org/content/ptb-xl/1.0.3/', 'notes': ['Patient-disjoint PTB-XL folds. Positive indicates NORM code. Fold 9 reserved. Targets concern normal-code recognition and carry no ADHD inference.'], 'rows': 21799, 'input_columns': 782, 'experiment_missing_cells': 11690, 'missing_cells_after_preprocessing': 0, 'train_rows': 17418, 'validation_rows': 0, 'test_rows': 2198, 'class_counts': {'negative': 12285, 'positive': 9514}, 'train_class_counts': {'negative': 9822, 'positive': 7596}, 'test_class_counts': {'negative': 1235, 'positive': 963}, 'target_range': [0.0, 1.0], 'sha256': {'ptbxl-features.csv': 'cd805ec672c305d0d5079bb87c83d629b91cf3534ce18d3717a960998d5e8b29', 'ptbxl-records.csv': '7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.2052 | 1.6812 | +39.50% |
| accuracy | 0.85259 | 0.85987 | +0.85% |
| precision | 0.7835 | 0.82014 | +4.68% |
| recall | 0.91693 | 0.87124 | -4.98% |
| f1 | 0.84498 | 0.84491 | -0.01% |
| roc_auc | 0.92791 | 0.93329 | +0.58% |
| average_precision | 0.87386 | 0.90547 | +3.62% |
| brier | 0.10507 | 0.11193 | +6.53% |
| parameters | 783 | 4.489e+05 | |
| training_seconds | 6.4782 | 33.56 | |
| cpu_seconds | 6.125 | 25.781 | |
| batch_inference_seconds | 0.020351 | 0.082744 | |
| rss_mib | 396.2 | 519.9 | |
| cumulative_process_peak_mib | 683.53 | 683.53 | |

Confusion matrices in TN/FP and FN/TP order: [[991, 244], [80, 883]] to [[1051, 184], [124, 839]]. False positives changed by -60. False negatives changed by +44.

Training cost was 5.2 times the baseline in wall time.
The deep model fell short on held-out F1 (0.8450 to 0.8449).
Train and held-out ROC_AUC were 0.9572 and 0.9279 for the baseline, and 0.9962 and 0.9333 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F640 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
