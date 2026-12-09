# Yuzhang Shang (F698)

## Paper selection

[QuEST: Low-bit Diffusion Model Quantization via Efficient Selective Finetuning](https://arxiv.org/abs/2402.03666)

QuEST studies selective fine-tuning of quantized diffusion models. Of the three references, it offers a direct precision-perturbation test. The other papers study token compression and encrypted federated updates.

## Original experiments

Use an occlusion and low-input-precision image benchmark, then evaluate the trained CNN before and after per-tensor symmetric 4-bit weight rounding. This is simulated quantization in floating-point storage. It does not measure diffusion generation quality, actual memory compression, inference speedup, or selective fine-tuning.

## Three tracker references

- [A Survey of Token Compression for Efficient Multimodal Large Language Models](https://openreview.net/forum?id=G2od9JVHkE)
- [DictPFL: Efficient and Private Federated Learning on Encrypted Gradients](https://doi.org/10.48550/arXiv.2510.21086)
- [QuEST: Low-bit Diffusion Model Quantization via Efficient Selective Finetuning](https://doi.org/10.48550/arXiv.2402.03666)

## Related real data

Dataset audit: {'source': 'https://github.com/zalandoresearch/fashion-mnist', 'notes': ['Seeded subset of official train and test partitions. Fashion labels are proxy labels.', 'Fixed corner occlusion applied to both arms', 'Fixed low-precision input quantization to eight intensity levels on the real dataset'], 'rows': 9200, 'input_columns': 784, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 7000, 'validation_rows': 0, 'test_rows': 2200, 'class_counts': {'negative': 6506, 'positive': 2694}, 'train_class_counts': {'negative': 4941, 'positive': 2059}, 'test_class_counts': {'negative': 1565, 'positive': 635}, 'target_range': [0.0, 1.0], 'sha256': {'train-images-idx3-ubyte.gz': '3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84', 'train-labels-idx1-ubyte.gz': 'a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845', 't10k-images-idx3-ubyte.gz': '346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073', 't10k-labels-idx1-ubyte.gz': '67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.90864 | 0.92045 | +1.30% |
| precision | 0.85 | 0.91367 | +7.49% |
| recall | 0.82992 | 0.8 | -3.61% |
| f1 | 0.83984 | 0.85306 | +1.57% |
| roc_auc | 0.9663 | 0.97866 | +1.28% |
| average_precision | 0.92925 | 0.9519 | +2.44% |
| brier | 0.064738 | 0.054415 | -15.95% |
| parameters | 785 | 1.1595e+05 | |
| training_seconds | 1.1834 | 54.708 | |
| cpu_seconds | 2.1406 | 93.594 | |
| batch_inference_seconds | 0.011127 | 1.1859 | |
| rss_mib | 273.25 | 505.44 | |
| cumulative_process_peak_mib | 395.1 | 505.45 | |

Simulated signed 4-bit weight rounding: {'accuracy': 0.9204545454545454, 'precision': 0.8993055555555556, 'recall': 0.815748031496063, 'f1': 0.8554913294797688, 'roc_auc': 0.978300923247214, 'average_precision': 0.9508160617178115, 'brier': 0.05377798069532485, 'confusion_matrix': [[1507, 58], [117, 518]]}

Confusion matrices in TN/FP and FN/TP order: [[1472, 93], [108, 527]] to [[1517, 48], [127, 508]]. False positives changed by -45. False negatives changed by +19.

Training cost was 46.2 times the baseline in wall time.
The deep model improved on held-out F1 (0.8398 to 0.8531).
Train and held-out ROC_AUC were 0.9842 and 0.9663 for the baseline, and 0.9802 and 0.9787 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 5, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F698 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
