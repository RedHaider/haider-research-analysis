# Xiaohui Liang (F653)

## Paper selection

[Stable Hand Pose Estimation under Tremor](https://durham-repository.worktribe.com/output/1139660)

The source describes a graph model with learned constraints between joints for tremor-robust pose estimation. I used the robustness idea, which is more experimentally tractable here than calibrated 3D forecasting and hierarchical action scoring.

## Original experiments

Test activity prediction under missing features on simulated sensors and real subject-held-out smartphone measurements. Structured hand geometry, tremor suppression, and pose accuracy are outside this experiment.

## Three tracker references

- [Stable Hand Pose Estimation under Tremor via Graph Neural Network](https://doi.org/10.1109/VR50410.2021.00044)
- [Uncertainty-aware calibrated 3D human motion forecasting with latent conformal prediction](https://doi.org/10.1016/j.patcog.2026.113144)
- [Hierarchical Graph Convolutional Networks for Action Quality Assessment](https://doi.org/10.1109/TCSVT.2023.3281413)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'notes': ['Published participant-disjoint split. Positive activity is walking downstairs', 'Simulated feature dropouts, replaced by train means and explicit indicators'], 'rows': 10299, 'input_columns': 1122, 'experiment_missing_cells': 577908, 'missing_cells_after_preprocessing': 0, 'train_rows': 7352, 'test_rows': 2947, 'class_counts': {'negative': 8893, 'positive': 1406}, 'train_class_counts': {'negative': 6366, 'positive': 986}, 'test_class_counts': {'negative': 2527, 'positive': 420}, 'target_range': [0.0, 1.0], 'sha256': {'uci-har-240.zip': '2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.97625 | 0.97828 | +0.21% |
| precision | 0.97814 | 0.9709 | -0.74% |
| recall | 0.85238 | 0.87381 | +2.51% |
| f1 | 0.91094 | 0.9198 | +0.97% |
| roc_auc | 0.99619 | 0.98389 | -1.23% |
| average_precision | 0.98063 | 0.96469 | -1.63% |
| brier | 0.018826 | 0.020575 | +9.29% |
| parameters | 1123 | 5.1418e+05 | |
| training_seconds | 0.29819 | 21.581 | |
| cpu_seconds | 0.46875 | 37.125 | |
| batch_inference_seconds | 0.023884 | 0.080454 | |
| rss_mib | 314.14 | 398.99 | |
| cumulative_process_peak_mib | 491.12 | 491.12 | |

Confusion matrices in TN/FP and FN/TP order: [[2519, 8], [62, 358]] to [[2516, 11], [53, 367]]. False positives changed by +3. False negatives changed by -9.

Training cost was 72.4 times the baseline in wall time.
The deep model improved on held-out F1 (0.9109 to 0.9198).
Train and held-out ROC_AUC were 1.0000 and 0.9962 for the baseline, and 1.0000 and 0.9839 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 18, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F653 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
