# Tucker Hermans (F578)

## Paper selection

[Learning Visual Shape Control of Novel 3D Deformable Objects from Partial-View Point Clouds](https://doi.org/10.1109/ICRA46639.2022.9812215)

The partial-view paper uses observed geometry to control deformable shapes. Its focus on incomplete visual information makes it closer to this benchmark than general affordance learning or diffusion goal generation.

## Original experiments

Compare visual classifiers using generated shapes and partly masked digit images. Recognition under occlusion is a proxy. No control policy or novel-object manipulation is measured.

## Three tracker references

- [Learning Visual Shape Control of Novel 3D Deformable Objects from Partial-View Point Clouds](https://doi.org/10.1109/ICRA46639.2022.9812215)
- [Decoupling behavior, perception, and control for autonomous learning of affordances](https://doi.org/10.1109/ICRA.2013.6631290)
- [DefFusionNet: Learning Multimodal Goal Shapes for Deformable Object Manipulation via a Diffusion-based Probabilistic Model](https://doi.org/10.48550/arXiv.2506.18779)

## Related real data

Dataset audit: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html', 'notes': ['One-vs-rest digit target 5. Digit identity is a shape-recognition proxy when the paper studies a different modality.'], 'rows': 1797, 'input_columns': 64, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 1347, 'validation_rows': 0, 'test_rows': 450, 'class_counts': {'negative': 1615, 'positive': 182}, 'train_class_counts': {'negative': 1211, 'positive': 136}, 'test_class_counts': {'negative': 404, 'positive': 46}, 'target_range': [0.0, 1.0], 'sha256': {}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.26078 | 0.43569 | +67.07% |
| accuracy | 0.98889 | 0.94889 | -4.04% |
| precision | 1 | 0.76744 | -23.26% |
| recall | 0.8913 | 0.71739 | -19.51% |
| f1 | 0.94253 | 0.74157 | -21.32% |
| roc_auc | 0.99198 | 0.97993 | -1.22% |
| average_precision | 0.96909 | 0.8758 | -9.63% |
| brier | 0.016492 | 0.034645 | +110.07% |
| parameters | 65 | 1.1595e+05 | |
| training_seconds | 0.01226 | 4.5313 | |
| cpu_seconds | 0.015625 | 3.5625 | |
| batch_inference_seconds | 0.00032428 | 0.042463 | |
| rss_mib | 262.05 | 352.35 | |
| cumulative_process_peak_mib | 262.05 | 352.43 | |

Confusion matrices in TN/FP and FN/TP order: [[404, 0], [5, 41]] to [[394, 10], [13, 33]]. False positives changed by +10. False negatives changed by +8.

Training cost was 369.6 times the baseline in wall time.
The deep model fell short on held-out F1 (0.9425 to 0.7416).
Train and held-out ROC_AUC were 0.9935 and 0.9920 for the baseline, and 0.9689 and 0.9799 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 5, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F578 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
