# Karthik Dantu (F619)

## Paper selection

[PyPose: A Library for Robot Learning with Physics-based Optimization](https://doi.org/10.1109/CVPR52729.2023.02109)

PyPose combines differentiable physics-based optimization with learning tools for robotics. Its measurement aspect transfers more directly to controlled sensor evaluation than the listed storage and coverage-planning papers.

## Original experiments

Compare classifiers on incomplete synthetic sensor features and held-out-person smartphone walking data. This tests sensor robustness. Neither robotics pose nor physics optimization is measured.

## Three tracker references

- [PyPose: A Library for Robot Learning with Physics-based Optimization](https://doi.org/10.1109/CVPR52729.2023.02109)
- [Demo: BlueMountain: An Architecture to Customize Data Management on Mobile Systems](https://doi.org/10.1145/3081333.3089327)
- [Scalable Coverage Path Planning of Multi-Robot Teams for Monitoring Non-Convex Areas](https://doi.org/10.1109/ICRA48506.2021.9561550)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'notes': ['Published participant-disjoint split. Positive activity is 1', 'Simulated feature dropouts, replaced by train means and explicit indicators'], 'rows': 10299, 'input_columns': 1122, 'experiment_missing_cells': 399539, 'missing_cells_after_preprocessing': 0, 'train_rows': 7352, 'validation_rows': 0, 'test_rows': 2947, 'class_counts': {'negative': 8577, 'positive': 1722}, 'train_class_counts': {'negative': 6126, 'positive': 1226}, 'test_class_counts': {'negative': 2451, 'positive': 496}, 'target_range': [0.0, 1.0], 'sha256': {'uci-har-240.zip': '2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.17241 | 0.40617 | +135.58% |
| accuracy | 0.98609 | 0.98134 | -0.48% |
| precision | 0.94175 | 0.94012 | -0.17% |
| recall | 0.97782 | 0.9496 | -2.89% |
| f1 | 0.95945 | 0.94483 | -1.52% |
| roc_auc | 0.99853 | 0.99691 | -0.16% |
| average_precision | 0.99297 | 0.98426 | -0.88% |
| brier | 0.011674 | 0.017103 | +46.51% |
| parameters | 1123 | 5.1418e+05 | |
| training_seconds | 0.45469 | 23.467 | |
| cpu_seconds | 0.46875 | 14.672 | |
| batch_inference_seconds | 0.02634 | 0.10096 | |
| rss_mib | 266.04 | 357.82 | |
| cumulative_process_peak_mib | 441.57 | 441.57 | |

Confusion matrices in TN/FP and FN/TP order: [[2421, 30], [11, 485]] to [[2421, 30], [25, 471]]. False positives changed by +0. False negatives changed by +14.

Training cost was 51.6 times the baseline in wall time.
The deep model fell short on held-out F1 (0.9594 to 0.9448).
Train and held-out ROC_AUC were 1.0000 and 0.9985 for the baseline, and 1.0000 and 0.9969 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F619 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
