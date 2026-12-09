# Zhuoyue Zhao (F631)

## Paper selection

[InferSpark: Statistical Inference at Scale](https://doi.org/10.1109/BIGCOMP.2019.8679482)

InferSpark addresses scalable statistical inference in Spark. This offers a clearer inference analogue than the persistence and join synopsis papers.

## Original experiments

Benchmark estimation of withheld spatial values under noisy inputs on synthetic fields and public digits. This is a local inference proxy with point predictions. It does not test Spark algorithms, parallel speedup or posterior accuracy.

## Three tracker references

- [InferSpark: Statistical Inference at Scale](https://doi.org/10.1109/BIGCOMP.2019.8679482)
- [At-the-time and Back-in-time Persistent Sketches](https://doi.org/10.1145/3448016.3452802)
- [Efficient Join Synopsis Maintenance for Data Warehouse](https://doi.org/10.1145/3318464.3389717)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html', 'notes': ['Fixed withheld center pixel, one image per split unit. Real images are a spatial interpolation proxy.', 'Independent Gaussian noise added only to observed test pixels (sigma in code); target retains original scale'], 'rows': 1797, 'input_columns': 63, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 1347, 'validation_rows': 0, 'test_rows': 450, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 0.35908 | 0.1373 | -61.76% |
| rmse | 0.39537 | 0.19254 | -51.30% |
| r2 | -0.13379 | 0.73111 | +646.47% |
| parameters | 0 | 3.1085e+05 | |
| training_seconds | 0.0001803 | 5.524 | |
| cpu_seconds | 0 | 4.375 | |
| batch_inference_seconds | 7.342e-05 | 0.011046 | |
| rss_mib | 261.47 | 337.7 | |
| cumulative_process_peak_mib | 261.62 | 337.7 | |

Training cost was 30637.9 times the baseline in wall time.
The deep model improved on held-out RMSE (0.3954 to 0.1925).
Train and held-out RMSE were 0.3936 and 0.3954 for the baseline, and 0.1600 and 0.1925 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'distance_power': 2}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F631 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
