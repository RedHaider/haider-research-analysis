# Jianyi Yang (F675)

## Paper selection

[3D-Learning](https://arxiv.org/abs/2602.02943)

The paper uses diffusion to represent difficult distributions for downstream decisions. I selected it over the two related ambiguity-modeling papers for its explicit prediction-to-decision framing.

## Original experiments

Test withheld-pixel recovery on generated smooth fields and real digit images with inverse-distance and residual estimators. Add measurement noise only to observed held-out pixels and compare robustness under shift. There is no diffusion adversary or downstream optimization objective, so the project does not validate decision robustness.

## Three tracker references

- [3D-Learning: Diffusion-Augmented Distributionally Robust Decision-Focused Learning](https://doi.org/10.48550/arXiv.2602.02943)
- [Distributionally Robust Optimization via Generative Ambiguity Modeling](https://doi.org/10.48550/arXiv.2602.08976)
- [Distributionally Robust Optimization via Diffusion Ambiguity Modeling](https://doi.org/10.48550/arXiv.2510.22757)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html', 'notes': ['Fixed withheld center pixel, one image per split unit. Real images are a spatial interpolation proxy.', 'Independent Gaussian noise added only to observed test pixels (sigma 0.12); target retains original scale'], 'rows': 1797, 'input_columns': 63, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 1347, 'validation_rows': 0, 'test_rows': 450, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 0.36009 | 0.13648 | -62.10% |
| rmse | 0.39619 | 0.18662 | -52.90% |
| r2 | -0.13846 | 0.74741 | +639.79% |
| parameters | 0 | 3.1085e+05 | |
| training_seconds | 0.0001391 | 5.3868 | |
| cpu_seconds | 0 | 6.4219 | |
| batch_inference_seconds | 6.268e-05 | 0.0089644 | |
| rss_mib | 261.46 | 338.71 | |
| cumulative_process_peak_mib | 261.61 | 338.71 | |

Training cost was 38725.9 times the baseline in wall time.
The deep model improved on held-out RMSE (0.3962 to 0.1866).
Train and held-out RMSE were 0.3936 and 0.3962 for the baseline, and 0.1266 and 0.1866 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'distance_power': 2}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F675 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
