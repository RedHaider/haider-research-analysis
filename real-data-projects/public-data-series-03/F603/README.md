# Monika Roznere (F603)

## Paper selection

[Towards a Reliable Heterogeneous Robotic Water Quality Monitoring System: An Experimental Analysis](https://doi.org/10.1007/978-3-030-71151-1_13)

The paper uses a heterogeneous robotic system to monitor water quality. I chose the field-sensing focus over object perception and underwater calibration.

## Original experiments

Forecast subsequent mean humidity from measurements with a chronological holdout. This tests monitoring of an environmental proxy. It does not forecast water quality or evaluate robots.

## Three tracker references

- [Towards a Reliable Heterogeneous Robotic Water Quality Monitoring System: An Experimental Analysis](https://doi.org/10.1007/978-3-030-71151-1_13)
- [Multi-modal Perception Dataset of In-water Objects for Autonomous Surface Vehicles](https://doi.org/10.48550/arXiv.2404.18411)
- [Underwater Dome-Port Camera Calibration: Modeling of Refraction and Offset through N-Sphere Camera Model](https://doi.org/10.1109/ICRA57147.2024.10611338)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction', 'notes': ['Source series: RH_6', 'Forecast horizon: 12 observations', 'Predict the mean of the next selected horizon observations from 24 previous readings. Chronological split with a 30-window gap.'], 'rows': 19700, 'input_columns': 24, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 14739, 'validation_rows': 0, 'test_rows': 4925, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [1.0, 99.90000000000002], 'sha256': {'appliances-energy.csv': '2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 3.3239 | 4.1178 | +23.88% |
| rmse | 5.786 | 6.2705 | +8.37% |
| r2 | 0.91879 | 0.90461 | -1.54% |
| parameters | 25 | 3.0336e+05 | |
| training_seconds | 0.0060179 | 14.833 | |
| cpu_seconds | 0 | 13.828 | |
| batch_inference_seconds | 0.0002679 | 0.061865 | |
| rss_mib | 271.45 | 345.18 | |
| cumulative_process_peak_mib | 288.51 | 345.19 | |

Training cost was 2464.8 times the baseline in wall time.
The deep model fell short on held-out RMSE (5.7860 to 6.2705).
Train and held-out RMSE were 4.1361 and 5.7860 for the baseline, and 4.0023 and 6.2705 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'alpha': 1, 'copy_X': True, 'fit_intercept': True, 'max_iter': None, 'positive': False, 'random_state': None, 'solver': 'auto', 'tol': 0.0001}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F603 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
