# Akshat Dave (F555)

## Paper selection

[Solving Inverse Computational Imaging Problems Using Deep Pixel-Level Prior](https://doi.org/10.1109/TCI.2018.2882698)

The pixel-level-prior study uses learned priors to solve inverse imaging tasks. It matches pixel recovery more directly than the event-camera or hidden-object papers.

## Original experiments

Estimate one withheld pixel using synthetic fields and real optical digits with extra held-out measurement noise. The baseline is fixed inverse-distance weighting. The test does not reproduce the original forward image-formation model.

## Three tracker references

- [Solving Inverse Computational Imaging Problems Using Deep Pixel-Level Prior](https://doi.org/10.1109/TCI.2018.2882698)
- [Event Cameras Meet SPADs for High-Speed, Low-Bandwidth Imaging](https://doi.org/10.1109/TPAMI.2025.3576698)
- [Enhancing Autonomous Navigation by Imaging Hidden Objects Using Single-Photon LiDAR](https://doi.org/10.1109/ICRA55743.2025.11128292)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html', 'notes': ['Fixed withheld center pixel, one image per split unit. Real images are a spatial interpolation proxy.', 'Independent Gaussian noise added only to observed test pixels (sigma in code); target retains original scale'], 'rows': 1797, 'input_columns': 63, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 1347, 'validation_rows': 0, 'test_rows': 450, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 0.36623 | 0.13606 | -62.85% |
| rmse | 0.40076 | 0.18544 | -53.73% |
| r2 | -0.071196 | 0.77064 | +1182.43% |
| parameters | 0 | 3.1085e+05 | |
| training_seconds | 0.0001886 | 4.6787 | |
| cpu_seconds | 0 | 3.5469 | |
| batch_inference_seconds | 6.54e-05 | 0.0092472 | |
| rss_mib | 261.56 | 338.23 | |
| cumulative_process_peak_mib | 261.7 | 338.23 | |

Training cost was 24807.6 times the baseline in wall time.
The deep model improved on held-out RMSE (0.4008 to 0.1854).
Train and held-out RMSE were 0.3966 and 0.4008 for the baseline, and 0.1522 and 0.1854 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'distance_power': 2}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F555 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
