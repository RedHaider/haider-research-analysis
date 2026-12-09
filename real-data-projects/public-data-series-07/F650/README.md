# Junichi Suzuki (F650)

## Paper selection

[Evolutionary Multiobjective Optimization for the Pickup and Delivery Problem with Time Windows and Demands](https://doi.org/10.1007/s11036-016-0709-5)

The routing paper optimizes delivery with time windows and demands. It has a clearer link to predicting exogenous conditions than the neuronal scheduling entry and complements the other delivery optimization paper.

## Original experiments

Compare forecasts of synthetic conditions and mean outdoor temperature over the next 12 observations on a fixed timeline. Weather is a planning input proxy. There is no route solver or measured routing gain.

## Three tracker references

- [Evolutionary Multiobjective Optimization for the Pickup and Delivery Problem with Time Windows and Demands](https://doi.org/10.1007/s11036-016-0709-5)
- [R2 Indicator based Multiobjective Memetic Optimization for the Pickup and Delivery Problem with Time Windows and Demands (PDP-TW-D)](https://doi.org/10.4108/icst.bict.2014.258229)
- [Noise-aware evolutionary TDMA optimization for neuronal signaling in medical sensor-actuator networks](https://doi.org/10.1145/2598394.2609854)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction', 'notes': ['Source series: T_out', 'Forecast horizon: 12 observations', 'Predict the mean of the next selected horizon observations from 24 previous readings. Chronological split with a 30-window gap.'], 'rows': 19700, 'input_columns': 24, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 14745, 'validation_rows': 0, 'test_rows': 4925, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [-4.938888888888889, 25.7625], 'sha256': {'appliances-energy.csv': '2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 0.50734 | 0.80686 | +59.04% |
| rmse | 0.69903 | 1.158 | +65.66% |
| r2 | 0.98499 | 0.95881 | -2.66% |
| parameters | 25 | 3.0336e+05 | |
| training_seconds | 0.0065567 | 19.463 | |
| cpu_seconds | 0 | 17.859 | |
| batch_inference_seconds | 0.0002954 | 0.11245 | |
| rss_mib | 271.55 | 344.99 | |
| cumulative_process_peak_mib | 288.53 | 344.99 | |

Training cost was 2968.3 times the baseline in wall time.
The deep model fell short on held-out RMSE (0.6990 to 1.1580).
Train and held-out RMSE were 0.5256 and 0.6990 for the baseline, and 0.5687 and 1.1580 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'alpha': 1, 'copy_X': True, 'fit_intercept': True, 'max_iter': None, 'positive': False, 'random_state': None, 'solver': 'auto', 'tol': 0.0001}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F650 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
