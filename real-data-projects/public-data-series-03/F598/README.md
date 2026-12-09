# Varun Shankar (F598)

## Paper selection

[Multiscale Graph Neural Network Autoencoders for Interpretable Scientific Machine Learning](https://doi.org/10.48550/arXiv.2302.06186)

The paper studies multiscale graph autoencoders for scientific data. Reconstruction is a clearer measurable task than comparing operator ensembles or testing incompressibility.

## Original experiments

Recover a withheld pixel from noisy observations on simulated fields and public digits. This is a point reconstruction proxy. A residual MLP does not test graph pooling, latent interpretability, or scientific field recovery.

## Three tracker references

- [Multiscale Graph Neural Network Autoencoders for Interpretable Scientific Machine Learning](https://doi.org/10.48550/arXiv.2302.06186)
- [Ensemble and Mixture-of-Experts DeepONets For Operator Learning](https://openreview.net/forum?id=MGdydNfWzQ)
- [Fluids You Can Trust: Property-Preserving Operator Learning for Incompressible Flows](https://doi.org/10.48550/arXiv.2602.15472)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html', 'notes': ['Fixed withheld center pixel, one image per split unit. Real images are a spatial interpolation proxy.', 'Independent Gaussian noise added only to observed test pixels (sigma in code); target retains original scale'], 'rows': 1797, 'input_columns': 63, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 1347, 'validation_rows': 0, 'test_rows': 450, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 0.329 | 0.21404 | -34.94% |
| rmse | 0.36918 | 0.28255 | -23.46% |
| r2 | 0.097784 | 0.47151 | +382.19% |
| parameters | 0 | 3.1085e+05 | |
| training_seconds | 0.0002354 | 4.1938 | |
| cpu_seconds | 0.015625 | 3.1094 | |
| batch_inference_seconds | 7.02e-05 | 0.0084936 | |
| rss_mib | 261.25 | 337.48 | |
| cumulative_process_peak_mib | 261.4 | 337.49 | |

Training cost was 17815.5 times the baseline in wall time.
The deep model improved on held-out RMSE (0.3692 to 0.2826).
Train and held-out RMSE were 0.3712 and 0.3692 for the baseline, and 0.1708 and 0.2826 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'distance_power': 2}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F598 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
