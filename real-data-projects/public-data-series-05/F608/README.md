# Octav Chipara (F608)

## Paper selection

[REWIMO](https://homepage.divms.uiowa.edu/~ochipara/papers/rewimo17.pdf)

The paper uses bandwidth reservation and two-phase scheduling to support mobile nodes. It provides a more concrete reliability question than the other communication overview or static memory paper.

## Original experiments

Simulate missing features and measure downstream outcome under a fixed dropout level. The activity data comes from separate test subjects. The experiment measures resilience of a classifier, not latency, wireless scheduling, or network delivery.

## Three tracker references

- [REWIMO: A Real-Time and Reliable Low-Power Wireless Mobile Network](https://doi.org/10.1145/3046677)
- [Real-time communication in low-power mobile wireless networks](https://doi.org/10.1109/CCNC.2016.7444862)
- [Static memory management for efficient mobile sensing applications](https://doi.org/10.1109/EMSOFT.2015.7318274)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'notes': ['Published participant-disjoint split. Positive activity is laying', 'Simulated feature dropouts, replaced by train means and explicit indicators'], 'rows': 10299, 'input_columns': 1122, 'experiment_missing_cells': 1038402, 'missing_cells_after_preprocessing': 0, 'train_rows': 7352, 'test_rows': 2947, 'class_counts': {'negative': 8355, 'positive': 1944}, 'train_class_counts': {'negative': 5945, 'positive': 1407}, 'test_class_counts': {'negative': 2410, 'positive': 537}, 'target_range': [0.0, 1.0], 'sha256': {'uci-har-240.zip': '2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.99932 | 0.99186 | -0.75% |
| precision | 1 | 0.99422 | -0.58% |
| recall | 0.99628 | 0.96089 | -3.55% |
| f1 | 0.99813 | 0.97727 | -2.09% |
| roc_auc | 1 | 0.99813 | -0.19% |
| average_precision | 1 | 0.99529 | -0.47% |
| brier | 0.00045838 | 0.0080584 | +1658.01% |
| parameters | 1123 | 5.1418e+05 | |
| training_seconds | 0.41343 | 26.837 | |
| cpu_seconds | 0.67188 | 47.125 | |
| batch_inference_seconds | 0.020349 | 0.086614 | |
| rss_mib | 225.72 | 345.36 | |
| cumulative_process_peak_mib | 395.17 | 395.17 | |

Confusion matrices in TN/FP and FN/TP order: [[2410, 0], [2, 535]] to [[2407, 3], [21, 516]]. False positives changed by +3. False negatives changed by +19.

Training cost was 64.9 times the baseline in wall time.
The deep model fell short on held-out F1 (0.9981 to 0.9773).
Train and held-out ROC_AUC were 1.0000 and 1.0000 for the baseline, and 1.0000 and 0.9981 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 18, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F608 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
