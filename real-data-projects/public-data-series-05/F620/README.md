# Sreyasee Das Bhattacharjee (F620)

## Paper selection

[Multimodal Context-Aware Feature Representation Learning](https://researchconnect.buffalo.edu/en/publications/multimodal-context-aware-feature-representation-learning-for-clas/)

The paper uses regional and contextual evidence for classification and localization. It provides the clearest regional-feature hypothesis of the listed retrieval, emotion, and localization papers.

## Original experiments

Compare spatial and linear classifiers under fixed occlusion on motifs and clothing. This isolates one visual aspect of the paper. No text fusion or localization metric is measured.

## Three tracker references

- [Multimodal Attentive Learning for Real-time Explainable Emotion Recognition in Conversations](https://doi.org/10.1109/ISCAS48785.2022.9938005)
- [Multimodal, Context-Aware, Feature Representation Learning for Classification and Localization](https://doi.org/10.1109/BigData47090.2019.9005499)
- [Semantic Enhanced Sketch Based Image Retrieval with Incomplete Multimodal Query](https://doi.org/10.1109/BigMM50055.2020.00022)

## Related real data

Dataset audit: {'source': 'https://github.com/zalandoresearch/fashion-mnist', 'notes': ['Seeded subset of official train and test partitions. Fashion labels are proxy labels.', 'Fixed corner occlusion applied to both arms'], 'rows': 9200, 'input_columns': 784, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 7000, 'test_rows': 2200, 'class_counts': {'negative': 6506, 'positive': 2694}, 'train_class_counts': {'negative': 4941, 'positive': 2059}, 'test_class_counts': {'negative': 1565, 'positive': 635}, 'target_range': [0.0, 1.0], 'sha256': {'train-images-idx3-ubyte.gz': '3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84', 'train-labels-idx1-ubyte.gz': 'a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845', 't10k-images-idx3-ubyte.gz': '346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073', 't10k-labels-idx1-ubyte.gz': '67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.90545 | 0.92818 | +2.51% |
| precision | 0.8438 | 0.90355 | +7.08% |
| recall | 0.8252 | 0.84094 | +1.91% |
| f1 | 0.83439 | 0.87113 | +4.40% |
| roc_auc | 0.96671 | 0.98137 | +1.52% |
| average_precision | 0.92907 | 0.95895 | +3.22% |
| brier | 0.064978 | 0.048922 | -24.71% |
| parameters | 785 | 1.1595e+05 | |
| training_seconds | 1.4483 | 77.103 | |
| cpu_seconds | 2.4375 | 133.39 | |
| batch_inference_seconds | 0.0136 | 1.3317 | |
| rss_mib | 318.46 | 505.98 | |
| cumulative_process_peak_mib | 440.26 | 506 | |

Confusion matrices in TN/FP and FN/TP order: [[1468, 97], [111, 524]] to [[1508, 57], [101, 534]]. False positives changed by -40. False negatives changed by -10.

Training cost was 53.2 times the baseline in wall time.
The deep model improved on held-out F1 (0.8344 to 0.8711).
Train and held-out ROC_AUC were 0.9840 and 0.9667 for the baseline, and 0.9843 and 0.9814 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 6, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F620 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
