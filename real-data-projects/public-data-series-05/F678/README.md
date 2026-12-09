# James Davis (F678)

## Paper selection

[SmartCS](https://arxiv.org/abs/2405.14323)

The work enables volunteer-facing computer-vision tools. I chose its transferable image evaluation question over the domain-specific litter removal and rip-current systems. The authors evaluate app creation and use in user studies, which addresses a distinct question from predictive performance.

## Original experiments

Train a convolutional image classifier and compare it with logistic regression under fixed occlusion. Fashion bags versus other clothing are a convenient real image proxy. These results do not validate citizen-science data, phone latency, or field performance.

## Three tracker references

- [AI for Green Spaces: Leveraging Autonomous Navigation and Computer Vision for Park Litter Removal](https://doi.org/10.48550/arXiv.2601.11876)
- [SmartCS: Enabling the Creation of ML-Powered Computer Vision Mobile Apps for Citizen Science Applications without Coding](https://doi.org/10.48550/arXiv.2405.14323)
- [RipScout: Realtime ML-Assisted Rip Current Detection and Automated Data Collection Using UAVs](https://doi.org/10.1109/JSTARS.2025.3543695)

## Related real data

Dataset audit: {'source': 'https://github.com/zalandoresearch/fashion-mnist', 'notes': ['Seeded subset of official train and test partitions. Fashion labels are proxy labels.', 'Fixed corner occlusion applied to both arms'], 'rows': 9200, 'input_columns': 784, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 7000, 'test_rows': 2200, 'class_counts': {'negative': 8266, 'positive': 934}, 'train_class_counts': {'negative': 6276, 'positive': 724}, 'test_class_counts': {'negative': 1990, 'positive': 210}, 'target_range': [0.0, 1.0], 'sha256': {'train-images-idx3-ubyte.gz': '3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84', 'train-labels-idx1-ubyte.gz': 'a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845', 't10k-images-idx3-ubyte.gz': '346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073', 't10k-labels-idx1-ubyte.gz': '67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.98227 | 0.99 | +0.79% |
| precision | 0.92118 | 0.97 | +5.30% |
| recall | 0.89048 | 0.92381 | +3.74% |
| f1 | 0.90557 | 0.94634 | +4.50% |
| roc_auc | 0.99352 | 0.99736 | +0.39% |
| average_precision | 0.96102 | 0.98278 | +2.26% |
| brier | 0.013935 | 0.0082418 | -40.85% |
| parameters | 785 | 1.1595e+05 | |
| training_seconds | 0.43551 | 58.82 | |
| cpu_seconds | 0.6875 | 111.05 | |
| batch_inference_seconds | 0.009189 | 1.1512 | |
| rss_mib | 360.51 | 558.48 | |
| cumulative_process_peak_mib | 481.37 | 558.54 | |

Confusion matrices in TN/FP and FN/TP order: [[1974, 16], [23, 187]] to [[1984, 6], [16, 194]]. False positives changed by -10. False negatives changed by -7.

Training cost was 135.1 times the baseline in wall time.
The deep model improved on held-out F1 (0.9056 to 0.9463).
Train and held-out ROC_AUC were 0.9971 and 0.9935 for the baseline, and 0.9974 and 0.9974 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 6, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F678 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
