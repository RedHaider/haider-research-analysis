# Sourya Roy (F612)

## Paper selection

[Exploiting Transitivity for Learning Person Re-Identification Models on a Budget](https://openaccess.thecvf.com/content_cvpr_2018/papers/Roy_Exploiting_Transitivity_for_CVPR_2018_paper.pdf)

The paper exploits transitive matches in an annotated camera network to reduce labeling effort. It offers a clearer visual evaluation setup than speaker localization or scalable unsupervised temporal learning. The paper evaluates cross-camera ranking on three datasets against fully labeled and reduced-label settings. Its reported label savings depend on the camera-network setup.

## Original experiments

The projects compare spatial and linear recognition on generated motifs and footwear categories. The classification setup isolates spatial representation. It does not implement transitivity, use person identities, or measure annotation savings.

## Three tracker references

- [Learning Long-Term Spatial-Temporal Graphs for Active Speaker Detection](https://doi.org/10.1007/978-3-031-19833-5_22)
- [Incorporating Scalability in Unsupervised Spatio- Temporal Feature Learning](https://doi.org/10.1109/ICASSP.2018.8461758)
- [Exploiting Transitivity for Learning Person Re-Identification Models on a Budget](https://openaccess.thecvf.com/content_cvpr_2018/html/Roy_Exploiting_Transitivity_for_CVPR_2018_paper.html)

## Related real data

Dataset audit: {'source': 'https://github.com/zalandoresearch/fashion-mnist', 'notes': ['Seeded subset of official train and test partitions. Fashion labels are proxy labels.'], 'rows': 9200, 'input_columns': 784, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 7000, 'test_rows': 2200, 'class_counts': {'negative': 6391, 'positive': 2809}, 'train_class_counts': {'negative': 4828, 'positive': 2172}, 'test_class_counts': {'negative': 1563, 'positive': 637}, 'target_range': [0.0, 1.0], 'sha256': {'train-images-idx3-ubyte.gz': '3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84', 'train-labels-idx1-ubyte.gz': 'a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845', 't10k-images-idx3-ubyte.gz': '346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073', 't10k-labels-idx1-ubyte.gz': '67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.99909 | 0.99864 | -0.05% |
| precision | 1 | 0.99843 | -0.16% |
| recall | 0.99686 | 0.99686 | +0.00% |
| f1 | 0.99843 | 0.99764 | -0.08% |
| roc_auc | 0.99991 | 0.99998 | +0.01% |
| average_precision | 0.99981 | 0.99996 | +0.02% |
| brier | 0.0011178 | 0.00098696 | -11.70% |
| parameters | 785 | 1.1595e+05 | |
| training_seconds | 0.16056 | 80.684 | |
| cpu_seconds | 0.25 | 152.22 | |
| batch_inference_seconds | 0.0095576 | 1.6199 | |
| rss_mib | 360.83 | 555.45 | |
| cumulative_process_peak_mib | 481.63 | 558.51 | |

Confusion matrices in TN/FP and FN/TP order: [[1563, 0], [2, 635]] to [[1562, 1], [2, 635]]. False positives changed by +1. False negatives changed by +0.

Training cost was 502.5 times the baseline in wall time.
The deep model fell short on held-out F1 (0.9984 to 0.9976).
Train and held-out ROC_AUC were 1.0000 and 0.9999 for the baseline, and 1.0000 and 1.0000 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 6, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F612 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
