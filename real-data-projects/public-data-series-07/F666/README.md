# Zhigang Deng (F666)

## Paper selection

[Learning Multimodal Motion Cues for Online End-of-Turn Prediction in Multi-Party Dialogue](https://doi.org/10.1145/3716553.3750756)

The dialogue paper combines motion cues to predict turn transitions. The motion input makes it a closer match than the radiology and animation entries.

## Original experiments

Compare predicted motion category under missing inputs using synthetic features and subject-disjoint smartphone data. The label is an activity class. Dialogue, speaker-turn boundaries and multimodal integration are outside this benchmark.

## Three tracker references

- [Learning Multimodal Motion Cues for Online End-of-Turn Prediction in Multi-Party Dialogue](https://doi.org/10.1145/3716553.3750756)
- [Enhancing Radiological Diagnosis: A Collaborative Approach Integrating AI and Human Expertise for Visual Miss Correction](https://doi.org/10.48550/arXiv.2406.19686)
- [A Deep Learning-Based Model for Head and Eye Motion Generation in Three-party Conversations](https://doi.org/10.1145/3340250)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'notes': ['Published participant-disjoint split. Positive activity is 2', 'Simulated feature dropouts, replaced by train means and explicit indicators'], 'rows': 10299, 'input_columns': 1122, 'experiment_missing_cells': 1232274, 'missing_cells_after_preprocessing': 0, 'train_rows': 7352, 'validation_rows': 0, 'test_rows': 2947, 'class_counts': {'negative': 8755, 'positive': 1544}, 'train_class_counts': {'negative': 6279, 'positive': 1073}, 'test_class_counts': {'negative': 2476, 'positive': 471}, 'target_range': [0.0, 1.0], 'sha256': {'uci-har-240.zip': '2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.47845 | 0.94342 | +97.18% |
| accuracy | 0.96369 | 0.962 | -0.18% |
| precision | 0.9505 | 0.93253 | -1.89% |
| recall | 0.81529 | 0.82166 | +0.78% |
| f1 | 0.87771 | 0.87359 | -0.47% |
| roc_auc | 0.99195 | 0.98905 | -0.29% |
| average_precision | 0.96082 | 0.95252 | -0.86% |
| brier | 0.028738 | 0.036004 | +25.28% |
| parameters | 1123 | 5.1418e+05 | |
| training_seconds | 0.48397 | 14.43 | |
| cpu_seconds | 0.46875 | 13.094 | |
| batch_inference_seconds | 0.024088 | 0.1011 | |
| rss_mib | 314.47 | 398.48 | |
| cumulative_process_peak_mib | 491.64 | 491.64 | |

Confusion matrices in TN/FP and FN/TP order: [[2456, 20], [87, 384]] to [[2448, 28], [84, 387]]. False positives changed by +8. False negatives changed by -3.

Training cost was 29.8 times the baseline in wall time.
The deep model fell short on held-out F1 (0.8777 to 0.8736).
Train and held-out ROC_AUC were 1.0000 and 0.9920 for the baseline, and 1.0000 and 0.9891 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F666 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
