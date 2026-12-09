# Tevfik Kosar (F626)

## Paper selection

[Energy-Efficient Data Transfer Optimization via Decision-Tree Based Uncertainty Reduction](https://doi.org/10.1109/ICCCN54977.2022.9868866)

The selected study uses historical transfer logs and a search procedure to optimize throughput and energy. The measured-energy angle is more amenable to this benchmark than the coordination survey or distributed GNN design.

## Original experiments

Compare ridge and residual prediction of the next three averaged energy readings on simulated and appliance-demand series. Chronological separation reduces adjacent-window leakage. Demand forecasting does not benchmark data transfer or its optimization.

## Three tracker references

- [How to Evaluate Distributed Coordination Systems?-A Survey and Analysis](https://doi.org/10.1109/TPDS.2025.3631614)
- [Energy-Efficient Data Transfer Optimization via Decision-Tree Based Uncertainty Reduction](https://doi.org/10.1109/ICCCN54977.2022.9868866)
- [RapidGNN: Energy and Communication-Efficient Distributed Training on Large-Scale Graph Neural Networks](https://doi.org/10.48550/arXiv.2509.05207)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction', 'notes': ['Source series: Appliances', 'Forecast horizon: 3 observations', 'Predict the mean of the next selected horizon observations from 24 previous readings. Chronological split with a 30-window gap.'], 'rows': 19709, 'input_columns': 24, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 14751, 'validation_rows': 0, 'test_rows': 4928, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [16.666666666666668, 850.0], 'sha256': {'appliances-energy.csv': '2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 29.237 | 28.156 | -3.70% |
| rmse | 57.876 | 56.996 | -1.52% |
| r2 | 0.43742 | 0.45438 | +3.88% |
| parameters | 25 | 3.0336e+05 | |
| training_seconds | 0.005948 | 20.615 | |
| cpu_seconds | 0 | 18.969 | |
| batch_inference_seconds | 0.00066378 | 0.103 | |
| rss_mib | 271.25 | 345.06 | |
| cumulative_process_peak_mib | 288.19 | 345.07 | |

Training cost was 3465.8 times the baseline in wall time.
The deep model improved on held-out RMSE (57.8757 to 56.9964).
Train and held-out RMSE were 68.5222 and 57.8757 for the baseline, and 62.9548 and 56.9964 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'alpha': 1, 'copy_X': True, 'fit_intercept': True, 'max_iter': None, 'positive': False, 'random_state': None, 'solver': 'auto', 'tol': 0.0001}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F626 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
