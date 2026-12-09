# Charalampos Chelmis (F633)

## Paper selection

[Predictive Modeling of Homeless Service Assignment: A Representation Learning Approach](https://doi.org/10.1609/aaai.v39i27.35052)

The service-assignment paper studies task-specific prediction with representation learning. I selected its predictive question over the library and knowledge-graph completion work.

## Original experiments

Compare logistic and residual models on a generated dataset and a higher-season shopping-session holdout. Shopping is an unrelated outcome proxy under temporal shift. There are no service recipients, assignment decisions or knowledge graphs in the experiment.

## Three tracker references

- [SparkKG-ML: A Library to Facilitate End-to-End Large-Scale Machine Learning Over Knowledge Graphs in Python](https://doi.org/10.1007/978-3-031-77847-6_1)
- [Retrieval-Reranker: A Two-Stage Pipeline for Knowledge Graph Completion](https://doi.org/10.1109/BigData66926.2025.11401469)
- [Predictive Modeling of Homeless Service Assignment: A Representation Learning Approach](https://doi.org/10.1609/aaai.v39i27.35052)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset', 'notes': ['Purchase is a public proxy label. Removed PageValues and duplicates; train-only one-hot vocabulary. Holdout: November and December sessions'], 'rows': 12205, 'input_columns': 72, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 7517, 'validation_rows': 0, 'test_rows': 4688, 'class_counts': {'negative': 10297, 'positive': 1908}, 'train_class_counts': {'negative': 6585, 'positive': 932}, 'test_class_counts': {'negative': 3712, 'positive': 976}, 'target_range': [0.0, 1.0], 'sha256': {'online_shoppers_intention.csv': 'b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.6833 | 2.0392 | +21.14% |
| accuracy | 0.79138 | 0.78072 | -1.35% |
| precision | 0.33333 | 0.27966 | -16.10% |
| recall | 0.0020492 | 0.033811 | +1550.00% |
| f1 | 0.0040733 | 0.060329 | +1381.08% |
| roc_auc | 0.67517 | 0.62591 | -7.30% |
| average_precision | 0.31824 | 0.27394 | -13.92% |
| brier | 0.16053 | 0.17594 | +9.60% |
| parameters | 73 | 3.1258e+05 | |
| training_seconds | 0.041672 | 11.011 | |
| cpu_seconds | 0.046875 | 10 | |
| batch_inference_seconds | 0.0032802 | 0.21143 | |
| rss_mib | 274.41 | 351.81 | |
| cumulative_process_peak_mib | 285.41 | 351.81 | |

Confusion matrices in TN/FP and FN/TP order: [[3708, 4], [974, 2]] to [[3627, 85], [943, 33]]. False positives changed by +81. False negatives changed by -31.

Training cost was 264.2 times the baseline in wall time.
The deep model improved on held-out F1 (0.0041 to 0.0603).
Train and held-out ROC_AUC were 0.7542 and 0.6752 for the baseline, and 0.8847 and 0.6259 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 9, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F633 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
