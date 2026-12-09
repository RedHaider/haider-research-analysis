# Ali Siahkoohi (F699)

## Paper selection

[A Deep-Learning Based Bayesian Approach to Seismic Imaging and Uncertainty Quantification](https://arxiv.org/abs/2001.04567)

The paper studies learned inversion and uncertainty in seismic imaging. The listed adjoint and multiphysics studies also address inverse problems, but this one makes the image-reconstruction question most explicit.

## Original experiments

Compare a residual point estimator with inverse-distance weighting for recovery of a withheld pixel in synthetic spatial fields and handwritten digit images. This is a simplified inverse task. No seismic data, uncertainty intervals or Bayesian posterior claims follow.

## Three tracker references

- [Adjoint operators enable fast and amortized machine learning based Bayesian uncertainty quantification](https://doi.org/10.1117/12.2651691)
- [A deep-learning based Bayesian approach to seismic imaging and uncertainty quantification](https://arxiv.org/abs/2001.04567)
- [Learned multiphysics inversion with differentiable programming and machine learning](https://doi.org/10.48550/arXiv.2304.05592)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html', 'notes': ['Fixed withheld center pixel, one image per split unit. Real images are a spatial interpolation proxy.'], 'rows': 1797, 'input_columns': 63, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 1347, 'validation_rows': 0, 'test_rows': 450, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 0.3594 | 0.103 | -71.34% |
| rmse | 0.39568 | 0.14897 | -62.35% |
| r2 | -0.13556 | 0.83904 | +718.93% |
| parameters | 0 | 3.1085e+05 | |
| training_seconds | 0.0001492 | 7.1412 | |
| cpu_seconds | 0 | 7.9688 | |
| batch_inference_seconds | 0.00015392 | 0.008582 | |
| rss_mib | 261.18 | 338.02 | |
| cumulative_process_peak_mib | 261.32 | 338.03 | |

Training cost was 47863.2 times the baseline in wall time.
The deep model improved on held-out RMSE (0.3957 to 0.1490).
Train and held-out RMSE were 0.3936 and 0.3957 for the baseline, and 0.1262 and 0.1490 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'distance_power': 2}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F699 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
