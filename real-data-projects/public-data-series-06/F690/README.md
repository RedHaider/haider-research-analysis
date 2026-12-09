# Abel Souza (F690)

## Paper selection

[CarbonEdge](https://doi.org/10.1145/3731545.3731576)

CarbonEdge studies exploiting regional carbon-intensity differences in edge workload management. I chose the energy decision topic over the sustainability overview and inference resilience paper to motivate a temporally honest prediction task.

## Original experiments

Forecast the mean of the next six energy observations from preceding values on a simulated series and public household data. Ridge and residual models use the same ordered holdout with an embargo. Household demand is a proxy and no geographic carbon intensity or routing decision is measured.

## Three tracker references

- [Sustainable Computing - Without the Hot Air](https://doi.org/10.48550/arXiv.2207.00081)
- [Enhancing Resilience in Distributed ML Inference Pipelines for Edge Computing](https://doi.org/10.1109/MILCOM61039.2024.10773652)
- [CarbonEdge: Leveraging Mesoscale Spatial Carbon-Intensity Variations for Low Carbon Edge Computing](https://doi.org/10.1145/3731545.3731576)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction', 'notes': ['Predict the mean of the next six observations from 24 previous readings. Chronological split with a 30-window gap.'], 'rows': 19706, 'input_columns': 24, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 14749, 'validation_rows': 0, 'test_rows': 4927, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [26.666666666666668, 720.0], 'sha256': {'appliances-energy.csv': '2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 31.581 | 30.439 | -3.62% |
| rmse | 53.472 | 53.715 | +0.45% |
| r2 | 0.39824 | 0.39276 | -1.38% |
| parameters | 25 | 3.0336e+05 | |
| training_seconds | 0.007953 | 27.419 | |
| cpu_seconds | 0.015625 | 47.141 | |
| batch_inference_seconds | 0.00036928 | 0.11706 | |
| rss_mib | 271.4 | 344.57 | |
| cumulative_process_peak_mib | 288.45 | 344.57 | |

Training cost was 3447.7 times the baseline in wall time.
The deep model fell short on held-out RMSE (53.4724 to 53.7153).
Train and held-out RMSE were 64.0791 and 53.4724 for the baseline, and 54.0013 and 53.7153 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'alpha': 1, 'copy_X': True, 'fit_intercept': True, 'max_iter': None, 'positive': False, 'random_state': None, 'solver': 'auto', 'tol': 0.0001}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F690 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
