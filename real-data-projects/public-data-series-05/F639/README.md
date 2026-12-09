# Silvia Nittel (F639)

## Paper selection

[Real-time inverse distance weighting interpolation](https://doi.org/10.1111/tgis.12458)

The paper studies online spatial interpolation from sensor readings. This gives a more direct numeric baseline than its disaster-mapping and general sensing alternatives.

## Original experiments

Train a nonlinear estimator against fixed distance-weighted interpolation for a held-out center pixel. Synthetic smooth fields and real digit pixels provide spatial proxies. Generalization to geographically distributed, moving, or asynchronously reporting sensors is untested.

## Three tracker references

- [Real-time inverse distance weighting interpolation for streaming sensor data](https://doi.org/10.1111/tgis.12458)
- [Real-time mapping of natural disasters using citizen update streams](https://doi.org/10.1080/13658816.2019.1639185)
- [Real-time sensor data streams](https://doi.org/10.1145/2826686.2826691)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html', 'notes': ['Fixed withheld center pixel, one image per split unit. Real images are a spatial interpolation proxy.'], 'rows': 1797, 'input_columns': 63, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 1347, 'test_rows': 450, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 0.3594 | 0.10166 | -71.71% |
| rmse | 0.39568 | 0.14042 | -64.51% |
| r2 | -0.13556 | 0.85699 | +732.17% |
| parameters | 0 | 3.1085e+05 | |
| training_seconds | 0.0002083 | 7.0018 | |
| cpu_seconds | 0 | 8.6719 | |
| batch_inference_seconds | 0.00015112 | 0.011169 | |
| rss_mib | 260.49 | 337.21 | |
| cumulative_process_peak_mib | 260.66 | 337.21 | |

Training cost was 33614.3 times the baseline in wall time.
The deep model improved on held-out RMSE (0.3957 to 0.1404).
Train and held-out RMSE were 0.3936 and 0.3957 for the baseline, and 0.1146 and 0.1404 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'distance_power': 2}
Deep settings: {'epochs': 18, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F639 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
