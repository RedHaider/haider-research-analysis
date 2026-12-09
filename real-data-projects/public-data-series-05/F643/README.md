# Ruizhe Ma (F643)

## Paper selection

[Two-stage prediction of machinery fault trend](https://www.sciencedirect.com/science/article/pii/S1051200421001895)

The paper uses a regression stage followed by fault-mode inference. It is more directly testable in a chronological setup than the two listed knowledge-graph studies.

## Original experiments

Forecast the next observation from 24 historical measurements with ridge versus a deep residual model. An ordered split with an embargo protects against overlapping-window leakage. Real household appliance energy is not an equipment-failure label, and the second-stage fault classifier was outside this experiment.

## Three tracker references

- [Two-stage prediction of machinery fault trend based on deep learning for time series analysis](https://doi.org/10.1016/j.dsp.2021.103150)
- [Machinery Fault Diagnosis Based on Deep Learning for Time Series Analysis and Knowledge Graphs](https://doi.org/10.1007/s11265-021-01718-3)
- [Time-aware knowledge graph reasoning for machinery fault prediction](https://doi.org/10.1016/j.cie.2025.111582)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction', 'notes': ['Predict the next observation using 24 previous readings. Chronological split with a 24-window gap.'], 'rows': 19711, 'input_columns': 24, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 14759, 'test_rows': 4928, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [10.0, 1080.0], 'sha256': {'appliances-energy.csv': '2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 26.223 | 26.039 | -0.70% |
| rmse | 58.43 | 58.485 | +0.09% |
| r2 | 0.56055 | 0.55972 | -0.15% |
| parameters | 25 | 3.0336e+05 | |
| training_seconds | 0.015828 | 31.657 | |
| cpu_seconds | 0 | 57.344 | |
| batch_inference_seconds | 0.00029266 | 0.09328 | |
| rss_mib | 270.54 | 345.2 | |
| cumulative_process_peak_mib | 287.83 | 345.21 | |

Training cost was 2000.1 times the baseline in wall time.
The deep model fell short on held-out RMSE (58.4302 to 58.4849).
Train and held-out RMSE were 67.6564 and 58.4302 for the baseline, and 55.9373 and 58.4849 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'alpha': 1, 'copy_X': True, 'fit_intercept': True, 'max_iter': None, 'positive': False, 'random_state': None, 'solver': 'auto', 'tol': 0.0001}
Deep settings: {'epochs': 18, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F643 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
