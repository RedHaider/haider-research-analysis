# Shandian Zhe (F580)

## Paper selection

[Inherently interpretable machine learning solutions to differential equations](https://doi.org/10.1007/s00366-023-01915-7)

The selected study seeks interpretable solutions to differential equations. Its predictive modeling theme is easier to exercise on a short ordered benchmark than graph operators or the traffic-specific formulation.

## Original experiments

Compare linear and residual forecasts on generated and real temperature sequences. This is a next-window prediction benchmark. It does not solve a differential equation or validate interpretability.

## Three tracker references

- [Inherently interpretable machine learning solutions to differential equations](https://doi.org/10.1007/s00366-023-01915-7)
- [Macroscopic Traffic Flow Modeling with Physics Regularized Gaussian Process: A New Insight into Machine Learning Applications](https://arxiv.org/abs/2002.02374)
- [Graph-Based Operator Learning from Limited Data on Irregular Domains](https://doi.org/10.48550/arXiv.2505.18923)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction', 'notes': ['Source series: T2', 'Forecast horizon: 4 observations', 'Predict the mean of the next selected horizon observations from 24 previous readings. Chronological split with a 30-window gap.'], 'rows': 19708, 'input_columns': 24, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 14753, 'validation_rows': 0, 'test_rows': 4927, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [16.1, 29.792500000000025], 'sha256': {'appliances-energy.csv': '2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 0.10291 | 0.4399 | +327.48% |
| rmse | 0.20226 | 0.86979 | +330.04% |
| r2 | 0.99379 | 0.88509 | -10.94% |
| parameters | 25 | 3.0336e+05 | |
| training_seconds | 0.0054034 | 18.147 | |
| cpu_seconds | 0.015625 | 16.953 | |
| batch_inference_seconds | 0.00040982 | 0.083108 | |
| rss_mib | 271.33 | 345.18 | |
| cumulative_process_peak_mib | 288.35 | 345.2 | |

Training cost was 3358.5 times the baseline in wall time.
The deep model fell short on held-out RMSE (0.2023 to 0.8698).
Train and held-out RMSE were 0.1173 and 0.2023 for the baseline, and 0.1215 and 0.8698 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'alpha': 1, 'copy_X': True, 'fit_intercept': True, 'max_iter': None, 'positive': False, 'random_state': None, 'solver': 'auto', 'tol': 0.0001}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F580 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
