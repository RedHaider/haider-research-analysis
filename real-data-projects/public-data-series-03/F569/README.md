# Tianxing Li (F569)

## Paper selection

[iRadar: Synthesizing Millimeter-Waves from Wearable Inertial Inputs for Human Gesture Sensing](https://doi.org/10.1109/INFOCOM55648.2025.11044481)

iRadar synthesizes sensing information from wearable inertial inputs. I chose it for its wearable modality over face touching and beam prediction.

## Original experiments

Benchmark feature loss on simulated inputs and subject-disjoint smartphone HAR, with walking upstairs as the positive activity. There is no radar reconstruction or gesture validation.

## Three tracker references

- [iRadar: Synthesizing Millimeter-Waves from Wearable Inertial Inputs for Human Gesture Sensing](https://doi.org/10.1109/INFOCOM55648.2025.11044481)
- [FaceTouch: Practical Face Touch Detection with a Multimodal Wearable System for Epidemiological Surveillance](https://doi.org/10.1145/3576842.3582368)
- [TBP: Temporal Beam Prediction for Mobile Millimeter-Wave Networks](https://doi.org/10.1109/JIOT.2024.3390611)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'notes': ['Published participant-disjoint split. Positive activity is 2', 'Simulated feature dropouts, replaced by train means and explicit indicators'], 'rows': 10299, 'input_columns': 1122, 'experiment_missing_cells': 399450, 'missing_cells_after_preprocessing': 0, 'train_rows': 7352, 'validation_rows': 0, 'test_rows': 2947, 'class_counts': {'negative': 8755, 'positive': 1544}, 'train_class_counts': {'negative': 6279, 'positive': 1073}, 'test_class_counts': {'negative': 2476, 'positive': 471}, 'target_range': [0.0, 1.0], 'sha256': {'uci-har-240.zip': '2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.41991 | 0.65984 | +57.14% |
| accuracy | 0.96573 | 0.96098 | -0.49% |
| precision | 0.94686 | 0.841 | -11.18% |
| recall | 0.83227 | 0.93206 | +11.99% |
| f1 | 0.88588 | 0.88419 | -0.19% |
| roc_auc | 0.99393 | 0.99236 | -0.16% |
| average_precision | 0.9636 | 0.96061 | -0.31% |
| brier | 0.026688 | 0.033834 | +26.78% |
| parameters | 1123 | 5.1418e+05 | |
| training_seconds | 0.38373 | 17.509 | |
| cpu_seconds | 0.375 | 11.781 | |
| batch_inference_seconds | 0.017076 | 0.076345 | |
| rss_mib | 314.13 | 386.11 | |
| cumulative_process_peak_mib | 491.29 | 491.29 | |

Confusion matrices in TN/FP and FN/TP order: [[2454, 22], [79, 392]] to [[2393, 83], [32, 439]]. False positives changed by +61. False negatives changed by -47.

Training cost was 45.6 times the baseline in wall time.
The deep model fell short on held-out F1 (0.8859 to 0.8842).
Train and held-out ROC_AUC were 1.0000 and 0.9939 for the baseline, and 1.0000 and 0.9924 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F569 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
