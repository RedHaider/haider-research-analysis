# Mohammad Hajiesmaili (F562)

## Paper selection

[Multi-objective Evolutionary Learning for Near Pareto-Optimal Optimization of Solar Deployment](https://doi.org/10.1145/3736425.3770115)

This paper optimizes solar deployment under competing objectives. It is the closest of the three to forecasting an environmental input for planning.

## Original experiments

Predict the mean of the next 18 recorded outdoor-temperature observations from earlier readings on a fixed ordered holdout. Temperature is a public planning proxy. The study does not estimate solar output or optimize deployment.

## Three tracker references

- [Multi-objective Evolutionary Learning for Near Pareto-Optimal Optimization of Solar Deployment](https://doi.org/10.1145/3736425.3770115)
- [Learning-Augmented 360° Video Streaming: Robust Viewport Adaptation with Simple Predictors](https://doi.org/10.1145/3793853.3795754)
- [Combinatorial Logistic Online Learning and Its Applications in Nonlinear Networked Systems](https://doi.org/10.1109/TON.2026.3663325)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction', 'notes': ['Source series: T_out', 'Forecast horizon: 18 observations', 'Predict the mean of the next selected horizon observations from 24 previous readings. Chronological split with a 30-window gap.'], 'rows': 19694, 'input_columns': 24, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 14728, 'validation_rows': 0, 'test_rows': 4924, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [-4.90679012345679, 25.547222222222224], 'sha256': {'appliances-energy.csv': '2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 0.77839 | 0.99542 | +27.88% |
| rmse | 1.0405 | 1.346 | +29.36% |
| r2 | 0.9663 | 0.9436 | -2.35% |
| parameters | 25 | 3.0336e+05 | |
| training_seconds | 0.014645 | 17.135 | |
| cpu_seconds | 0.015625 | 15.891 | |
| batch_inference_seconds | 0.00056734 | 0.084813 | |
| rss_mib | 272.07 | 345 | |
| cumulative_process_peak_mib | 289.2 | 345.01 | |

Training cost was 1170.0 times the baseline in wall time.
The deep model fell short on held-out RMSE (1.0405 to 1.3460).
Train and held-out RMSE were 0.7597 and 1.0405 for the baseline, and 0.8350 and 1.3460 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'alpha': 1, 'copy_X': True, 'fit_intercept': True, 'max_iter': None, 'positive': False, 'random_state': None, 'solver': 'auto', 'tol': 0.0001}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F562 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
