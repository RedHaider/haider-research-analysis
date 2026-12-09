# Sijia Liu (F570)

## Paper selection

[Saliency Guided Adversarial Training for Learning Generalizable Features with Applications to Medical Imaging Classification System](https://doi.org/10.48550/arXiv.2209.04326)

The work uses saliency to guide training toward more generalizable image features. The cited medical-imaging setting aligns with an image perturbation comparison more directly than the two continual-learning papers.

## Original experiments

Compare CNN and logistic regression on generated shapes and occluded BreastMNIST images. Occlusion is shared by both arms. The study tests recognition under a fixed perturbation, without adversarial or saliency-guided training, clinical deployment, or external validation.

## Three tracker references

- [Saliency Guided Adversarial Training for Learning Generalizable Features with Applications to Medical Imaging Classification System](https://doi.org/10.48550/arXiv.2209.04326)
- [Adaptively Integrated Knowledge Distillation and Prediction Uncertainty for Continual Learning](https://doi.org/10.48550/arXiv.2301.07316)
- [Preserving Earlier Knowledge in Continual Learning with the Help of All Previous Feature Extractors](https://arxiv.org/abs/2104.13614)

## Related real data

Dataset audit: {'source': 'https://medmnist.com/', 'notes': ['Official BreastMNIST split, positive class follows source label 1. Fixed test and train occlusion in the same image region.'], 'rows': 702, 'input_columns': 784, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 546, 'validation_rows': 0, 'test_rows': 156, 'class_counts': {'negative': 189, 'positive': 513}, 'train_class_counts': {'negative': 147, 'positive': 399}, 'test_class_counts': {'negative': 42, 'positive': 114}, 'target_range': [0.0, 1.0], 'sha256': {'breastmnist.npz': '3a22d2a4625e7dd8903f0f59030e81a3d0c222bece2e5e10927456cb50efdec1'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.3919 | 0.95237 | -31.58% |
| accuracy | 0.78846 | 0.71154 | -9.76% |
| precision | 0.81395 | 0.74126 | -8.93% |
| recall | 0.92105 | 0.92982 | +0.95% |
| f1 | 0.8642 | 0.8249 | -4.55% |
| roc_auc | 0.82707 | 0.64077 | -22.53% |
| average_precision | 0.91021 | 0.83707 | -8.04% |
| brier | 0.14312 | 0.20195 | +41.10% |
| parameters | 785 | 1.1595e+05 | |
| training_seconds | 0.079272 | 9.2172 | |
| cpu_seconds | 0.078125 | 8.0312 | |
| batch_inference_seconds | 0.00070056 | 0.14264 | |
| rss_mib | 262.67 | 394.8 | |
| cumulative_process_peak_mib | 270.63 | 437.51 | |

Confusion matrices in TN/FP and FN/TP order: [[18, 24], [9, 105]] to [[5, 37], [8, 106]]. False positives changed by +13. False negatives changed by -1.

Training cost was 116.3 times the baseline in wall time.
The deep model fell short on held-out F1 (0.8642 to 0.8249).
Train and held-out ROC_AUC were 0.9382 and 0.8271 for the baseline, and 0.6619 and 0.6408 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 5, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F570 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
