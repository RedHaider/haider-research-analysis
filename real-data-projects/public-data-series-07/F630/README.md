# Yaxiong Xie (F630)

## Paper selection

[Towards Robust Gesture Recognition by Characterizing the Sensing Quality of WiFi Signals](https://doi.org/10.1145/3517241)

The WiFi paper studies improving robustness by characterizing sensing quality. That transfers most directly to a lost-measurement stress test compared with the vital-sign and positioning-calibration entries.

## Original experiments

Compare prediction under randomly missing features. Real smartphone sessions are subject-disjoint and use a laying target. No wireless waveform, vital sign or environmental deployment outcome was measured.

## Three tracker references

- [From Single-Point to Multi-Point Reflection Modeling: Robust Vital Signs Monitoring via mmWave Sensing](https://doi.org/10.1109/TMC.2024.3450318)
- [LoCal: An Automatic Location Attribute Calibration Approach for Large-Scale Deployment of mmWave-based Sensing Systems](https://doi.org/10.1145/3631436)
- [Towards Robust Gesture Recognition by Characterizing the Sensing Quality of WiFi Signals](https://doi.org/10.1145/3517241)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'notes': ['Published participant-disjoint split. Positive activity is 6', 'Simulated feature dropouts, replaced by train means and explicit indicators'], 'rows': 10299, 'input_columns': 1122, 'experiment_missing_cells': 709606, 'missing_cells_after_preprocessing': 0, 'train_rows': 7352, 'validation_rows': 0, 'test_rows': 2947, 'class_counts': {'negative': 8355, 'positive': 1944}, 'train_class_counts': {'negative': 5945, 'positive': 1407}, 'test_class_counts': {'negative': 2410, 'positive': 537}, 'target_range': [0.0, 1.0], 'sha256': {'uci-har-240.zip': '2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.0094102 | 0.2255 | +2296.38% |
| accuracy | 0.99898 | 0.99118 | -0.78% |
| precision | 0.99813 | 0.9904 | -0.77% |
| recall | 0.99628 | 0.96089 | -3.55% |
| f1 | 0.9972 | 0.97543 | -2.18% |
| roc_auc | 1 | 0.99718 | -0.28% |
| average_precision | 0.99999 | 0.9942 | -0.58% |
| brier | 0.00068729 | 0.0086262 | +1155.09% |
| parameters | 1123 | 5.1418e+05 | |
| training_seconds | 0.43221 | 13.905 | |
| cpu_seconds | 0.40625 | 12.859 | |
| batch_inference_seconds | 0.032098 | 0.093742 | |
| rss_mib | 314.17 | 394.62 | |
| cumulative_process_peak_mib | 491.36 | 491.36 | |

Confusion matrices in TN/FP and FN/TP order: [[2409, 1], [2, 535]] to [[2405, 5], [21, 516]]. False positives changed by +4. False negatives changed by +19.

Training cost was 32.2 times the baseline in wall time.
The deep model fell short on held-out F1 (0.9972 to 0.9754).
Train and held-out ROC_AUC were 1.0000 and 1.0000 for the baseline, and 1.0000 and 0.9972 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F630 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
