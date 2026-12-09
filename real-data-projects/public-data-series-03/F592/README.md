# Malek Adjouadi (F592)

## Paper selection

[A unique color-coded visualization system with multimodal information fusion and deep learning in a longitudinal study of Alzheimer's disease](https://doi.org/10.1016/j.artmed.2023.102543)

The longitudinal imaging paper uses multimodal visualization and deep learning. It is closer to combining clinical signal-derived predictors than the imaging-genetics and neuron-model references.

## Original experiments

Train on simulated records and PTB-XL ECG features linked by record ID, with NORM as the label and patient-separated folds. This demonstrates an evaluation protocol for clinical signals. It does not assess Alzheimer disease or an EEG spiking model.

## Three tracker references

- [A unique color-coded visualization system with multimodal information fusion and deep learning in a longitudinal study of Alzheimer's disease](https://doi.org/10.1016/j.artmed.2023.102543)
- [A Neuroimaging Feature Extraction Model for Imaging Genetics with Application to Alzheimer's Disease](https://doi.org/10.1109/BIBE.2017.00-85)
- [A Cross-Correlated Delay Shift Supervised Learning Method for Spiking Neurons with Application to Interictal Spike Detection in Epilepsy](https://doi.org/10.1142/S0129065717500022)

## Related real data

Dataset audit: {'source': 'https://physionet.org/content/ptb-xl/1.0.3/', 'notes': ['Patient-disjoint PTB-XL folds. Positive indicates NORM code. Fold 9 reserved. Targets concern normal-code recognition and carry no ADHD inference.'], 'rows': 21799, 'input_columns': 782, 'experiment_missing_cells': 11690, 'missing_cells_after_preprocessing': 0, 'train_rows': 17418, 'validation_rows': 0, 'test_rows': 2198, 'class_counts': {'negative': 12285, 'positive': 9514}, 'train_class_counts': {'negative': 9822, 'positive': 7596}, 'test_class_counts': {'negative': 1235, 'positive': 963}, 'target_range': [0.0, 1.0], 'sha256': {'ptbxl-features.csv': 'cd805ec672c305d0d5079bb87c83d629b91cf3534ce18d3717a960998d5e8b29', 'ptbxl-records.csv': '7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.2052 | 1.7584 | +45.90% |
| accuracy | 0.85259 | 0.85259 | +0.00% |
| precision | 0.7835 | 0.80989 | +3.37% |
| recall | 0.91693 | 0.86708 | -5.44% |
| f1 | 0.84498 | 0.83751 | -0.88% |
| roc_auc | 0.92791 | 0.9287 | +0.08% |
| average_precision | 0.87386 | 0.89443 | +2.35% |
| brier | 0.10507 | 0.11851 | +12.79% |
| parameters | 783 | 4.489e+05 | |
| training_seconds | 4.5531 | 30.679 | |
| cpu_seconds | 4.5312 | 23.969 | |
| batch_inference_seconds | 0.016692 | 0.069507 | |
| rss_mib | 624.26 | 697.55 | |
| cumulative_process_peak_mib | 922.53 | 922.53 | |

Confusion matrices in TN/FP and FN/TP order: [[991, 244], [80, 883]] to [[1039, 196], [128, 835]]. False positives changed by -48. False negatives changed by +48.

Training cost was 6.7 times the baseline in wall time.
The deep model fell short on held-out F1 (0.8450 to 0.8375).
Train and held-out ROC_AUC were 0.9572 and 0.9279 for the baseline, and 0.9970 and 0.9287 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 10, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F592 real. Fixed seeds, CPU PyTorch 2.7.1, one thread. Timings are single-run wall times and five-batch inference averages. Up to three independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
