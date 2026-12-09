# Yadi Cao (F693)

## Paper selection

[Efficient Learning of Mesh-Based Physical Simulation with Bi-Stride Multi-Scale Graph Neural Network](https://proceedings.mlr.press/v202/cao23a.html)

The paper uses graph coarsening and multiscale message passing to make mesh rollouts tractable. It is a more concrete predictive study than the survey and offers a complementary physical forecasting angle to PlasticityNet.

## Original experiments

Compare ridge and a deep residual model on chronological next-step sequences, including UCI appliance energy. The proxy measures learned forecasting under time shift. It does not assess mesh discretization, long rollouts, or CFD accuracy.

## Three tracker references

- [Recent Advances on Machine Learning for Computational Fluid Dynamics: A Survey](https://doi.org/10.48550/arXiv.2408.12171)
- [Efficient Learning of Mesh-Based Physical Simulation with Bi-Stride Multi-Scale Graph Neural Network](https://proceedings.mlr.press/v202/cao23a.html)
- [PlasticityNet: Learning to Simulate Metal, Sand, and Snow for Optimization Time Integration](https://papers.nips.cc/paper_files/paper/2022/hash/b235f0b417e8bf270c0cb19fe0b82c1e-Abstract-Conference.html)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction', 'notes': ['Predict the next observation using 24 previous readings. Chronological split with a 24-window gap.'], 'rows': 19711, 'input_columns': 24, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 14759, 'validation_rows': 0, 'test_rows': 4928, 'class_counts': None, 'train_class_counts': None, 'test_class_counts': None, 'target_range': [10.0, 1080.0], 'sha256': {'appliances-energy.csv': '2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| mae | 26.223 | 29.912 | +14.07% |
| rmse | 58.43 | 59.868 | +2.46% |
| r2 | 0.56055 | 0.53865 | -3.91% |
| parameters | 25 | 3.0336e+05 | |
| training_seconds | 0.0083632 | 24.839 | |
| cpu_seconds | 0 | 44.578 | |
| batch_inference_seconds | 0.00035582 | 0.081084 | |
| rss_mib | 271.09 | 344.92 | |
| cumulative_process_peak_mib | 288.3 | 344.93 | |

Training cost was 2970.1 times the baseline in wall time.
The deep model fell short on held-out RMSE (58.4302 to 59.8680).
Train and held-out RMSE were 67.6564 and 58.4302 for the baseline, and 57.2367 and 59.8680 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'alpha': 1, 'copy_X': True, 'fit_intercept': True, 'max_iter': None, 'positive': False, 'random_state': None, 'solver': 'auto', 'tol': 0.0001}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F693 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
