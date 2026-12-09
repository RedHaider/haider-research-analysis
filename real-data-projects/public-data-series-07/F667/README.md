# Omprakash Gnawali (F667)

## Paper selection

[Wireless Sensor Network for in situ Soil Moisture Monitoring](https://doi.org/10.5220/0010261500250036)

The field-sensing paper documents wireless soil-moisture measurements. Its environmental measurements transfer more directly to a forecasting study than the energy-neutral system and dissemination protocol papers.

## Original experiments

Forecast subsequent mean outdoor humidity using a chronological split and an embargo. A synthetic series provides a controlled comparison. The public target is humidity and no soil-moisture, coverage or network reliability claims follow.

## Three tracker references

- [Wireless Sensor Network for in situ Soil Moisture Monitoring](https://doi.org/10.5220/0010261500250036)
- [Modeling and implementation of energy neutral sensing systems](https://doi.org/10.1145/2534208.2534211)
- [CodeDrip: Improving data dissemination for wireless sensor networks with network coding](https://doi.org/10.1016/j.adhoc.2016.09.023)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction', 'notes': ['Source series: RH_out', 'Forecast horizon: 6 observations', 'Predict the mean of the next selected horizon observations from 24 previous readings. Chronological split with a 30-window gap.'], 'rows': 19706, 'input_columns': 24, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 14749, 'validation_rows': 0, 'test_rows': 4927, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [25.027777777777782, 100.0], 'sha256': {'appliances-energy.csv': '2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 1.2343 | 1.6449 | +33.26% |
| rmse | 1.8358 | 2.3735 | +29.29% |
| r2 | 0.98983 | 0.983 | -0.69% |
| parameters | 25 | 3.0336e+05 | |
| training_seconds | 0.010957 | 16.264 | |
| cpu_seconds | 0.015625 | 14.938 | |
| batch_inference_seconds | 0.00033238 | 0.070127 | |
| rss_mib | 271.27 | 344.48 | |
| cumulative_process_peak_mib | 288.58 | 344.48 | |

Training cost was 1484.3 times the baseline in wall time.
The deep model fell short on held-out RMSE (1.8358 to 2.3735).
Train and held-out RMSE were 1.5980 and 1.8358 for the baseline, and 1.8313 and 2.3735 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'alpha': 1, 'copy_X': True, 'fit_intercept': True, 'max_iter': None, 'positive': False, 'random_state': None, 'solver': 'auto', 'tol': 0.0001}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F667 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
