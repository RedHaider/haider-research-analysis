# Dirk Reiners (F697)

## Paper selection

[Structural Health Monitoring of a Foot Bridge in Virtual Reality Environment](https://arxiv.org/abs/2112.03470)

The study uses streamed bridge sensor measurements for structural monitoring and visualization. I chose it over the two augmented-reality interaction papers because it directly motivates sensor reliability.

## Original experiments

Compare sensor classification under feature masking on simulated vectors and subject-disjoint smartphone data. The real label is an activity proxy for shifts in measured motion. Bridge damage identification, vibration transfer and VR usability remain untested.

## Three tracker references

- [Structural Health Monitoring of a Foot Bridge in Virtual Reality Environment](https://arxiv.org/abs/2112.03470)
- [Perception and Proxemics with Virtual Humans on Transparent Display Installations in Augmented Reality](https://doi.org/10.1109/ISMAR59233.2023.00053)
- [ARIA: Toward Human-Centered Embodied AI Instruction in Real-Time Augmented Reality](https://doi.org/10.1145/3742413.3789163)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'notes': ['Published participant-disjoint split. Positive activity is walking upstairs', 'Simulated feature dropouts, replaced by train means and explicit indicators'], 'rows': 10299, 'input_columns': 1122, 'experiment_missing_cells': 577908, 'missing_cells_after_preprocessing': 0, 'train_rows': 7352, 'validation_rows': 0, 'test_rows': 2947, 'class_counts': {'negative': 8755, 'positive': 1544}, 'train_class_counts': {'negative': 6279, 'positive': 1073}, 'test_class_counts': {'negative': 2476, 'positive': 471}, 'target_range': [0.0, 1.0], 'sha256': {'uci-har-240.zip': '2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.96776 | 0.97082 | +0.32% |
| precision | 0.96078 | 0.91939 | -4.31% |
| recall | 0.83227 | 0.89597 | +7.65% |
| f1 | 0.89192 | 0.90753 | +1.75% |
| roc_auc | 0.99488 | 0.99367 | -0.12% |
| average_precision | 0.97058 | 0.97029 | -0.03% |
| brier | 0.024216 | 0.027889 | +15.17% |
| parameters | 1123 | 5.1418e+05 | |
| training_seconds | 0.3584 | 17.413 | |
| cpu_seconds | 0.57812 | 28.938 | |
| batch_inference_seconds | 0.021356 | 0.060873 | |
| rss_mib | 314.32 | 399.05 | |
| cumulative_process_peak_mib | 491.12 | 491.12 | |

Confusion matrices in TN/FP and FN/TP order: [[2460, 16], [79, 392]] to [[2439, 37], [49, 422]]. False positives changed by +21. False negatives changed by -30.

Training cost was 48.6 times the baseline in wall time.
The deep model improved on held-out F1 (0.8919 to 0.9075).
Train and held-out ROC_AUC were 1.0000 and 0.9949 for the baseline, and 1.0000 and 0.9937 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F697 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
