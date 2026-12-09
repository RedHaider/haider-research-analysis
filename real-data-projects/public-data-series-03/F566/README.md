# Grant Van Horn (F566)

## Paper selection

[You May Speak Freely: Improving the Fine-Grained Visual Recognition Capabilities of Multimodal Large Language Models with Answer Extraction](https://doi.org/10.48550/arXiv.2510.14885)

This work uses answer extraction to evaluate fine-grained visual recognition. It gives a more direct recognition benchmark than model selection or human-machine coordination.

## Original experiments

Train a CNN and linear classifier on simulated directional patterns and one-vs-rest digit recognition. The latter measures narrow visual recognition, without multimodal prompting or answer extraction.

## Three tracker references

- [You May Speak Freely: Improving the Fine-Grained Visual Recognition Capabilities of Multimodal Large Language Models with Answer Extraction](https://doi.org/10.48550/arXiv.2510.14885)
- [Consensus-Driven Active Model Selection](https://doi.org/10.48550/arXiv.2507.23771)
- [The Ignorant Led by the Blind: A Hybrid Human-Machine Vision System for Fine-Grained Categorization](https://doi.org/10.1007/s11263-014-0698-4)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html', 'notes': ['One-vs-rest digit target 9. Digit identity is a shape-recognition proxy when the paper studies a different modality.'], 'rows': 1797, 'input_columns': 64, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 1347, 'validation_rows': 0, 'test_rows': 450, 'class_counts': {'negative': 1617, 'positive': 180}, 'train_class_counts': {'negative': 1212, 'positive': 135}, 'test_class_counts': {'negative': 405, 'positive': 45}, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.27039 | 0.45459 | +68.12% |
| accuracy | 0.98 | 0.96 | -2.04% |
| precision | 1 | 0.8 | -20.00% |
| recall | 0.8 | 0.8 | +0.00% |
| f1 | 0.88889 | 0.8 | -10.00% |
| roc_auc | 0.99051 | 0.97251 | -1.82% |
| average_precision | 0.96216 | 0.88087 | -8.45% |
| brier | 0.017706 | 0.03293 | +85.99% |
| parameters | 65 | 1.1595e+05 | |
| training_seconds | 0.010276 | 9.5206 | |
| cpu_seconds | 0.015625 | 4.2188 | |
| batch_inference_seconds | 0.0002662 | 0.0803 | |
| rss_mib | 262.45 | 349.8 | |
| cumulative_process_peak_mib | 262.45 | 352.76 | |

Confusion matrices in TN/FP and FN/TP order: [[405, 0], [9, 36]] to [[396, 9], [9, 36]]. False positives changed by +9. False negatives changed by +0.

Training cost was 926.5 times the baseline in wall time.
The deep model fell short on held-out F1 (0.8889 to 0.8000).
Train and held-out ROC_AUC were 0.9974 and 0.9905 for the baseline, and 0.9922 and 0.9725 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 5, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F566 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
