# Daniel Haehn (F646)

## Paper selection

[Boostlet.Js: Medical Image Processing Plugins for the Web via Javascript Injection](https://doi.org/10.1109/ISBI60581.2025.10981020)

Boostlet.js explores practical browser-based medical image processing. It gives a more direct image-quality evaluation question than cloud storage or intraoperative visualization.

## Original experiments

Compare CNN and linear models on simulated patterns and occluded BreastMNIST images. The public split is predefined. This is an offline benchmark. No browser runtime, clinical deployment or independent-site performance is measured.

## Three tracker references

- [Boostlet.Js: Medical Image Processing Plugins for the Web via Javascript Injection](https://doi.org/10.1109/ISBI60581.2025.10981020)
- [CHIPS - A Service for Collecting, Organizing, Processing, and Sharing Medical Image Data in the Cloud](https://doi.org/10.1007/978-3-319-67186-4_3)
- [Optimizing registration uncertainty visualization to support intraoperative decision-making during brain tumor resection](https://doi.org/10.1007/s11548-025-03407-z)

## Related real data

Dataset audit: {'source': 'https://medmnist.com/', 'notes': ['Official BreastMNIST split, positive class follows source label 1. Fixed test and train occlusion in the same image region.'], 'rows': 702, 'input_columns': 784, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 546, 'validation_rows': 0, 'test_rows': 156, 'class_counts': {'negative': 189, 'positive': 513}, 'train_class_counts': {'negative': 147, 'positive': 399}, 'test_class_counts': {'negative': 42, 'positive': 114}, 'target_range': [0.0, 1.0], 'sha256': {'breastmnist.npz': '3a22d2a4625e7dd8903f0f59030e81a3d0c222bece2e5e10927456cb50efdec1'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.3365 | 0.88707 | -33.63% |
| accuracy | 0.78205 | 0.71795 | -8.20% |
| precision | 0.80769 | 0.74306 | -8.00% |
| recall | 0.92105 | 0.9386 | +1.90% |
| f1 | 0.86066 | 0.82946 | -3.62% |
| roc_auc | 0.83187 | 0.66103 | -20.54% |
| average_precision | 0.91692 | 0.83427 | -9.01% |
| brier | 0.14133 | 0.20432 | +44.57% |
| parameters | 785 | 1.1595e+05 | |
| training_seconds | 0.085621 | 9.6799 | |
| cpu_seconds | 0.078125 | 8.2031 | |
| batch_inference_seconds | 0.0009525 | 0.16597 | |
| rss_mib | 262.1 | 455.47 | |
| cumulative_process_peak_mib | 270.07 | 455.98 | |

Confusion matrices in TN/FP and FN/TP order: [[17, 25], [9, 105]] to [[5, 37], [7, 107]]. False positives changed by +12. False negatives changed by -2.

Training cost was 113.1 times the baseline in wall time.
The deep model fell short on held-out F1 (0.8607 to 0.8295).
Train and held-out ROC_AUC were 0.9389 and 0.8319 for the baseline, and 0.6870 and 0.6610 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 4, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F646 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
