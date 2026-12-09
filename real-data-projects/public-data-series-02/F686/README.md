# Katia Obraczka (F686)

## Paper selection

[Machine Learning for Next-Generation Intelligent Transportation Systems](https://doi.org/10.1002/ett.4427)

The survey covers learning in transportation systems. I chose its perception angle over greenhouse communication and the editorial because it can motivate a vision quality-control benchmark.

## Original experiments

Compare linear and CNN models under occlusion on simulated spatial patterns and Fashion-MNIST. Clothing classes are a visual proxy. This does not use traffic data or establish transportation safety, field detection performance, or latency requirements.

## Three tracker references

- [Machine learning for next-generation intelligent transportation systems: A survey](https://doi.org/10.1002/ett.4427)
- [Greenhouse Sensing using Chirp-Based VLC with a Solar Panel for Energy Harvesting and Data Downlink](https://doi.org/10.1145/3722572.3727931)
- [SBRC 2024 special issue - cross-layer advances for resilient and intelligent communication systems](https://doi.org/10.1007/s12243-025-01116-x)

## Related real data

Dataset audit: {'source': 'https://github.com/zalandoresearch/fashion-mnist', 'notes': ['Seeded subset of official train and test partitions. Fashion labels are proxy labels.', 'Fixed corner occlusion applied to both arms'], 'rows': 9200, 'input_columns': 784, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 7000, 'validation_rows': 0, 'test_rows': 2200, 'class_counts': {'negative': 8266, 'positive': 934}, 'train_class_counts': {'negative': 6276, 'positive': 724}, 'test_class_counts': {'negative': 1990, 'positive': 210}, 'target_range': [0.0, 1.0], 'sha256': {'train-images-idx3-ubyte.gz': '3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84', 'train-labels-idx1-ubyte.gz': 'a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845', 't10k-images-idx3-ubyte.gz': '346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073', 't10k-labels-idx1-ubyte.gz': '67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.98227 | 0.98864 | +0.65% |
| precision | 0.92118 | 0.95122 | +3.26% |
| recall | 0.89048 | 0.92857 | +4.28% |
| f1 | 0.90557 | 0.93976 | +3.78% |
| roc_auc | 0.99352 | 0.99687 | +0.34% |
| average_precision | 0.96102 | 0.9804 | +2.02% |
| brier | 0.013935 | 0.0084974 | -39.02% |
| parameters | 785 | 1.1595e+05 | |
| training_seconds | 0.48901 | 49.268 | |
| cpu_seconds | 0.73438 | 92.469 | |
| batch_inference_seconds | 0.01389 | 1.1472 | |
| rss_mib | 361.38 | 557.85 | |
| cumulative_process_peak_mib | 482.2 | 557.86 | |

Confusion matrices in TN/FP and FN/TP order: [[1974, 16], [23, 187]] to [[1980, 10], [15, 195]]. False positives changed by -6. False negatives changed by -8.

Training cost was 100.8 times the baseline in wall time.
The deep model improved on held-out F1 (0.9056 to 0.9398).
Train and held-out ROC_AUC were 0.9971 and 0.9935 for the baseline, and 0.9968 and 0.9969 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 5, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F686 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
