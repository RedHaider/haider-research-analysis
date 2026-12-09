# Bo Sheng (F645)

## Paper selection

[Learning-Based Dynamic Memory Allocation Schemes for Apache Spark Data Processing](https://doi.org/10.1109/TCC.2023.3329129)

The Spark allocation paper uses learning to anticipate memory needs and reduce latency, which is more amenable to an ordered forecasting protocol than game-theoretic sharing or cloud detection.

## Original experiments

Compare models on generated demand and subsequent mean household lighting demand using chronological partitions. This approximates demand prediction. It does not test memory allocation or production Spark jobs.

## Three tracker references

- [A Game-theoretic Framework for Revenue Sharing in Edge-Cloud Computing System](https://doi.org/10.1109/PCCC.2018.8710866)
- [Learning-Based Dynamic Memory Allocation Schemes for Apache Spark Data Processing](https://doi.org/10.1109/TCC.2023.3329129)
- [CODS: Cloud-assisted Object Detection for Streaming Videos on Edge Devices](https://doi.org/10.1109/IPCCC51483.2021.9679395)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction', 'notes': ['Source series: lights', 'Forecast horizon: 8 observations', 'Predict the mean of the next selected horizon observations from 24 previous readings. Chronological split with a 30-window gap.'], 'rows': 19704, 'input_columns': 24, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 14748, 'validation_rows': 0, 'test_rows': 4926, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [0.0, 37.5], 'sha256': {'appliances-energy.csv': '2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 2.1249 | 2.7084 | +27.46% |
| rmse | 3.3683 | 3.572 | +6.05% |
| r2 | 0.45069 | 0.38226 | -15.18% |
| parameters | 25 | 3.0336e+05 | |
| training_seconds | 0.0070993 | 19.612 | |
| cpu_seconds | 0 | 17.969 | |
| batch_inference_seconds | 0.00035638 | 0.11085 | |
| rss_mib | 271.03 | 345.13 | |
| cumulative_process_peak_mib | 287.74 | 345.14 | |

Training cost was 2762.5 times the baseline in wall time.
The deep model fell short on held-out RMSE (3.3683 to 3.5720).
Train and held-out RMSE were 4.8074 and 3.3683 for the baseline, and 4.6525 and 3.5720 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'alpha': 1, 'copy_X': True, 'fit_intercept': True, 'max_iter': None, 'positive': False, 'random_state': None, 'solver': 'auto', 'tol': 0.0001}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F645 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
