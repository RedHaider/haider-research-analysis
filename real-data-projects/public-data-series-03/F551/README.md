# Lijun Yin (F551)

## Paper selection

[The First Vision For Vitals (V4V) Challenge for Non-Contact Video-Based Physiological Estimation](https://doi.org/10.1109/ICCVW54120.2021.00310)

Vision for Vitals provides a benchmark for physiological estimation from video. Its subject holdout question motivates a signal robustness test more directly than action-unit or pain recognition.

## Original experiments

Classify a smartphone motion label with feature dropout on disjoint subjects. The model processes inertial features. No physiology, video, or camera-derived vital sign is estimated.

## Three tracker references

- [The First Vision For Vitals (V4V) Challenge for Non-Contact Video-Based Physiological Estimation](https://doi.org/10.1109/ICCVW54120.2021.00310)
- [Exploiting Semantic Embedding and Visual Feature for Facial Action Unit Detection](https://openaccess.thecvf.com/content/CVPR2021/html/Yang_Exploiting_Semantic_Embedding_and_Visual_Feature_for_Facial_Action_Unit_CVPR_2021_paper.html)
- [Clinical Valid Pain Database with Biomarker and Visual Information for Pain Level Analysis](https://doi.org/10.1109/FG.2018.00084)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'notes': ['Published participant-disjoint split. Positive activity is 5', 'Simulated feature dropouts, replaced by train means and explicit indicators'], 'rows': 10299, 'input_columns': 1122, 'experiment_missing_cells': 709670, 'missing_cells_after_preprocessing': 0, 'train_rows': 7352, 'validation_rows': 0, 'test_rows': 2947, 'class_counts': {'negative': 8393, 'positive': 1906}, 'train_class_counts': {'negative': 5978, 'positive': 1374}, 'test_class_counts': {'negative': 2415, 'positive': 532}, 'target_range': [0.0, 1.0], 'sha256': {'uci-har-240.zip': '2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.1202 | 1.0606 | -5.32% |
| accuracy | 0.94096 | 0.95046 | +1.01% |
| precision | 0.80651 | 0.8422 | +4.43% |
| recall | 0.88534 | 0.89286 | +0.85% |
| f1 | 0.84409 | 0.86679 | +2.69% |
| roc_auc | 0.98089 | 0.9839 | +0.31% |
| average_precision | 0.90661 | 0.93291 | +2.90% |
| brier | 0.049501 | 0.045899 | -7.28% |
| parameters | 1123 | 5.1418e+05 | |
| training_seconds | 0.5296 | 12.524 | |
| cpu_seconds | 0.53125 | 11.484 | |
| batch_inference_seconds | 0.021362 | 0.080822 | |
| rss_mib | 225.29 | 340.24 | |
| cumulative_process_peak_mib | 471.41 | 471.41 | |

Confusion matrices in TN/FP and FN/TP order: [[2302, 113], [61, 471]] to [[2326, 89], [57, 475]]. False positives changed by -24. False negatives changed by -4.

Training cost was 23.6 times the baseline in wall time.
The deep model improved on held-out F1 (0.8441 to 0.8668).
Train and held-out ROC_AUC were 1.0000 and 0.9809 for the baseline, and 1.0000 and 0.9839 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F551 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
