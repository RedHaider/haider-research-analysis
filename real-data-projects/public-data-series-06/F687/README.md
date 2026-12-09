# Alex Pang (F687)

## Paper selection

[Flow-Based Rip Current Detection and Visualization](https://repository.library.noaa.gov/view/noaa/50033)

The paper uses motion patterns to detect or visualize currents. The UAV acquisition and citizen-science papers focus on collection or participation. I chose the flow paper to motivate a controlled spatial-pattern comparison.

## Original experiments

Compare CNN and linear baselines on noisy oblique paths and footwear categories from Fashion-MNIST. Real images serve as a visual proxy. The study has no ocean footage, optical-flow validation, or water-safety outcome.

## Three tracker references

- [Flow-Based Rip Current Detection and Visualization](https://doi.org/10.1109/ACCESS.2022.3140340)
- [RipScout: Realtime ML-Assisted Rip Current Detection and Automated Data Collection Using UAVs](https://doi.org/10.1109/JSTARS.2025.3543695)
- [WIP: Citizen Science Tools with Machine Learning as a Pathway to Engage High School Students in Research](https://doi.org/10.1109/FIE61694.2024.10893200)

## Related real data

Dataset audit: {'source': 'https://github.com/zalandoresearch/fashion-mnist', 'notes': ['Seeded subset of official train and test partitions. Fashion labels are proxy labels.'], 'rows': 9200, 'input_columns': 784, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 7000, 'validation_rows': 0, 'test_rows': 2200, 'class_counts': {'negative': 6391, 'positive': 2809}, 'train_class_counts': {'negative': 4828, 'positive': 2172}, 'test_class_counts': {'negative': 1563, 'positive': 637}, 'target_range': [0.0, 1.0], 'sha256': {'train-images-idx3-ubyte.gz': '3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84', 'train-labels-idx1-ubyte.gz': 'a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845', 't10k-images-idx3-ubyte.gz': '346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073', 't10k-labels-idx1-ubyte.gz': '67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.99909 | 0.99818 | -0.09% |
| precision | 1 | 0.99686 | -0.31% |
| recall | 0.99686 | 0.99686 | +0.00% |
| f1 | 0.99843 | 0.99686 | -0.16% |
| roc_auc | 0.99991 | 0.99999 | +0.01% |
| average_precision | 0.99981 | 0.99997 | +0.02% |
| brier | 0.0011178 | 0.0013684 | +22.42% |
| parameters | 785 | 1.1595e+05 | |
| training_seconds | 0.17743 | 53.763 | |
| cpu_seconds | 0.29688 | 100.75 | |
| batch_inference_seconds | 0.011221 | 1.1994 | |
| rss_mib | 361.82 | 526.77 | |
| cumulative_process_peak_mib | 482.65 | 558.11 | |

Confusion matrices in TN/FP and FN/TP order: [[1563, 0], [2, 635]] to [[1561, 2], [2, 635]]. False positives changed by +2. False negatives changed by +0.

Training cost was 303.0 times the baseline in wall time.
The deep model fell short on held-out F1 (0.9984 to 0.9969).
Train and held-out ROC_AUC were 1.0000 and 0.9999 for the baseline, and 1.0000 and 1.0000 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 5, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F687 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
