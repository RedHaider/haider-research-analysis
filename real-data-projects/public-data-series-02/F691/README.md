# Cihang Xie (F691)

## Paper selection

[OpenVision](https://arxiv.org/abs/2505.04601)

OpenVision evaluates visual representations across a family of encoders. I selected it over adversarial detection and embodied-agent robustness because visual representation can be compared directly with a fixed baseline.

## Original experiments

Compare a three-layer CNN with logistic regression under fixed corner occlusion on simulated shapes and Fashion-MNIST. This tests spatial inductive bias in small images. It does not evaluate the OpenVision encoders or multimodal transfer.

## Three tracker references

- [OpenVision: A Fully-Open, Cost-Effective Family of Advanced Vision Encoders for Multimodal Learning](https://doi.org/10.48550/arXiv.2505.04601)
- [Robust and Accurate Object Detection via Adversarial Learning](https://openaccess.thecvf.com/content/CVPR2021/html/Chen_Robust_and_Accurate_Object_Detection_via_Adversarial_Learning_CVPR_2021_paper.html)
- [Navigation as Attackers Wish? Towards Building Robust Embodied Agents under Federated Learning](https://doi.org/10.18653/v1/2024.naacl-long.57)

## Related real data

Dataset audit: {'source': 'https://github.com/zalandoresearch/fashion-mnist', 'notes': ['Seeded subset of official train and test partitions. Fashion labels are proxy labels.', 'Fixed corner occlusion applied to both arms'], 'rows': 9200, 'input_columns': 784, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 7000, 'validation_rows': 0, 'test_rows': 2200, 'class_counts': {'negative': 6506, 'positive': 2694}, 'train_class_counts': {'negative': 4941, 'positive': 2059}, 'test_class_counts': {'negative': 1565, 'positive': 635}, 'target_range': [0.0, 1.0], 'sha256': {'train-images-idx3-ubyte.gz': '3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84', 'train-labels-idx1-ubyte.gz': 'a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845', 't10k-images-idx3-ubyte.gz': '346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073', 't10k-labels-idx1-ubyte.gz': '67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.90545 | 0.92273 | +1.91% |
| precision | 0.8438 | 0.91297 | +8.20% |
| recall | 0.8252 | 0.80945 | -1.91% |
| f1 | 0.83439 | 0.8581 | +2.84% |
| roc_auc | 0.96671 | 0.97928 | +1.30% |
| average_precision | 0.92907 | 0.95357 | +2.64% |
| brier | 0.064978 | 0.052897 | -18.59% |
| parameters | 785 | 1.1595e+05 | |
| training_seconds | 1.7137 | 60.71 | |
| cpu_seconds | 2.8125 | 111.81 | |
| batch_inference_seconds | 0.015363 | 1.4434 | |
| rss_mib | 361.73 | 495.45 | |
| cumulative_process_peak_mib | 482.56 | 495.45 | |

Confusion matrices in TN/FP and FN/TP order: [[1468, 97], [111, 524]] to [[1516, 49], [121, 514]]. False positives changed by -48. False negatives changed by +10.

Training cost was 35.4 times the baseline in wall time.
The deep model improved on held-out F1 (0.8344 to 0.8581).
Train and held-out ROC_AUC were 0.9840 and 0.9667 for the baseline, and 0.9811 and 0.9793 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 5, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F691 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
