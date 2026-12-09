# Yu Kong (F567)

## Paper selection

[H-MoRe: Learning Human-centric Motion Representation for Action Analysis](https://openaccess.thecvf.com/content/CVPR2025/html/Huang_H-MoRe_Learning_Human-centric_Motion_Representation_for_Action_Analysis_CVPR_2025_paper.html)

H-MoRe learns representations centered on human motion. It has a more direct evaluation connection to activity recognition than instruction-video understanding or video generation.

## Original experiments

Use subject-disjoint smartphone HAR under missing observations. This tests an activity classifier with hand-engineered inertial features. It does not use the paper's motion representations or video setting.

## Three tracker references

- [H-MoRe: Learning Human-centric Motion Representation for Action Analysis](https://openaccess.thecvf.com/content/CVPR2025/html/Huang_H-MoRe_Learning_Human-centric_Motion_Representation_for_Action_Analysis_CVPR_2025_paper.html)
- [Towards Object-centric Understanding for Instructional Videos](https://doi.org/10.48550/arXiv.2512.03479)
- [Show Me: Unifying Instructional Image and Video Generation with Diffusion Models](https://doi.org/10.48550/arXiv.2511.17839)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'notes': ['Published participant-disjoint split. Positive activity is 3', 'Simulated feature dropouts, replaced by train means and explicit indicators'], 'rows': 10299, 'input_columns': 1122, 'experiment_missing_cells': 1076631, 'missing_cells_after_preprocessing': 0, 'train_rows': 7352, 'validation_rows': 0, 'test_rows': 2947, 'class_counts': {'negative': 8893, 'positive': 1406}, 'train_class_counts': {'negative': 6366, 'positive': 986}, 'test_class_counts': {'negative': 2527, 'positive': 420}, 'target_range': [0.0, 1.0], 'sha256': {'uci-har-240.zip': '2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 0.27691 | 0.76846 | +177.51% |
| accuracy | 0.9793 | 0.96776 | -1.18% |
| precision | 0.95908 | 0.92876 | -3.16% |
| recall | 0.89286 | 0.8381 | -6.13% |
| f1 | 0.92478 | 0.8811 | -4.72% |
| roc_auc | 0.99596 | 0.98944 | -0.66% |
| average_precision | 0.9797 | 0.95439 | -2.58% |
| brier | 0.016995 | 0.029996 | +76.50% |
| parameters | 1123 | 5.1418e+05 | |
| training_seconds | 0.318 | 12.278 | |
| cpu_seconds | 0.3125 | 11.266 | |
| batch_inference_seconds | 0.022845 | 0.084384 | |
| rss_mib | 314.93 | 398.32 | |
| cumulative_process_peak_mib | 492.14 | 492.14 | |

Confusion matrices in TN/FP and FN/TP order: [[2511, 16], [45, 375]] to [[2500, 27], [68, 352]]. False positives changed by +11. False negatives changed by +23.

Training cost was 38.6 times the baseline in wall time.
The deep model fell short on held-out F1 (0.9248 to 0.8811).
Train and held-out ROC_AUC were 1.0000 and 0.9960 for the baseline, and 1.0000 and 0.9894 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F567 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
