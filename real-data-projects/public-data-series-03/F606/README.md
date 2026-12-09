# Ruofeng Liu (F606)

## Paper selection

[SEGALL: A Unified Active Learning Framework for Wireless Sensing Data Segmentation](https://doi.org/10.1145/3749492)

SEGALL targets learning useful segmentations with limited labels for wireless sensing. It offers a stronger controlled-evaluation link than the testbed demo and fusion review.

## Original experiments

The experiment compares fixed-window activity classification under missing inputs. It uses all available labels and does not model active acquisition or segmentation-boundary quality.

## Three tracker references

- [SEGALL: A Unified Active Learning Framework for Wireless Sensing Data Segmentation](https://doi.org/10.1145/3749492)
- [Demo: Real-time mmWave Radar Human Sensing Testbed](https://doi.org/10.1145/3636534.3698860)
- [Multi-Modal Fusion Sensing: A Comprehensive Review of Millimeter-Wave Radar and Its Integration With Other Modalities](https://doi.org/10.1109/COMST.2024.3398004)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'notes': ['Published participant-disjoint split. Positive activity is 4', 'Simulated feature dropouts, replaced by train means and explicit indicators'], 'rows': 10299, 'input_columns': 1122, 'experiment_missing_cells': 1231526, 'missing_cells_after_preprocessing': 0, 'train_rows': 7352, 'validation_rows': 0, 'test_rows': 2947, 'class_counts': {'negative': 8522, 'positive': 1777}, 'train_class_counts': {'negative': 6066, 'positive': 1286}, 'test_class_counts': {'negative': 2456, 'positive': 491}, 'target_range': [0.0, 1.0], 'sha256': {'uci-har-240.zip': '2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.2739 | 1.0268 | -19.40% |
| accuracy | 0.93655 | 0.94469 | +0.87% |
| precision | 0.81933 | 0.89048 | +8.68% |
| recall | 0.7943 | 0.76171 | -4.10% |
| f1 | 0.80662 | 0.82108 | +1.79% |
| roc_auc | 0.97031 | 0.97684 | +0.67% |
| average_precision | 0.87635 | 0.8981 | +2.48% |
| brier | 0.056123 | 0.049084 | -12.54% |
| parameters | 1123 | 5.1418e+05 | |
| training_seconds | 1.014 | 12.265 | |
| cpu_seconds | 1.0312 | 11.234 | |
| batch_inference_seconds | 0.020245 | 0.078514 | |
| rss_mib | 314.82 | 398.36 | |
| cumulative_process_peak_mib | 492.04 | 492.04 | |

Confusion matrices in TN/FP and FN/TP order: [[2370, 86], [101, 390]] to [[2410, 46], [117, 374]]. False positives changed by -40. False negatives changed by +16.

Training cost was 12.1 times the baseline in wall time.
The deep model improved on held-out F1 (0.8066 to 0.8211).
Train and held-out ROC_AUC were 1.0000 and 0.9703 for the baseline, and 1.0000 and 0.9768 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F606 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
