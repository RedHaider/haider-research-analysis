# Yingxue Zhang (F583)

## Paper selection

[Sub-Graph Learning for Spatiotemporal Forecasting via Knowledge Distillation](https://doi.org/10.48550/arXiv.2211.09740)

The paper uses subgraph learning and distillation to forecast spatiotemporal data. Forecasting is the clearest directly measurable theme among the three entries.

## Original experiments

Forecast a subsequent mean temperature from ordered windows. UCI Appliances T6 is a univariate outdoor-area measurement. The study uses no graph, teacher model, or distillation.

## Three tracker references

- [Sub-Graph Learning for Spatiotemporal Forecasting via Knowledge Distillation](https://doi.org/10.48550/arXiv.2211.09740)
- [Arterial Traffic Optimization Algorithm Based on Deep Reinforcement Learning and Green Wave Coordination Control in Complex Lane Queuing Conditions](https://doi.org/10.1007/978-981-99-9640-7_30)
- [An End-To-End Graph Attention Network Hashing for Cross-Modal Retrieval](https://papers.nips.cc/paper_files/paper/2024/hash/03e7eaa586f0990c633f8a8e57e08ca6-Abstract-Conference.html)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction', 'notes': ['Source series: T6', 'Forecast horizon: 9 observations', 'Predict the mean of the next selected horizon observations from 24 previous readings. Chronological split with a 30-window gap.'], 'rows': 19703, 'input_columns': 24, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 14744, 'validation_rows': 0, 'test_rows': 4926, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [-5.879506172839506, 28.14330158730159], 'sha256': {'appliances-energy.csv': '2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 0.62741 | 1.0593 | +68.83% |
| rmse | 0.9401 | 1.5389 | +63.70% |
| r2 | 0.98011 | 0.94669 | -3.41% |
| parameters | 25 | 3.0336e+05 | |
| training_seconds | 0.0098434 | 17.361 | |
| cpu_seconds | 0.015625 | 16.234 | |
| batch_inference_seconds | 0.000548 | 0.077222 | |
| rss_mib | 271 | 345.26 | |
| cumulative_process_peak_mib | 288.06 | 345.26 | |

Training cost was 1763.7 times the baseline in wall time.
The deep model fell short on held-out RMSE (0.9401 to 1.5389).
Train and held-out RMSE were 0.5543 and 0.9401 for the baseline, and 0.5809 and 1.5389 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'alpha': 1, 'copy_X': True, 'fit_intercept': True, 'max_iter': None, 'positive': False, 'random_state': None, 'solver': 'auto', 'tol': 0.0001}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F583 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
