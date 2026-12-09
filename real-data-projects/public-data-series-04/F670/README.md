# Jingchao Ni (F670)
University of Houston

## Selected paper

[MELODY](https://arxiv.org/html/2401.10338)

MELODY combines online feature extraction, a deep one-class model and a supervised detector. I selected it over the dynamic-graph and earlier unsupervised time-series articles because the released study documents feature pooling and model ablations.

## Experiment design

Compare a logistic model on three summary features with histogram gradient boosting on enriched features. Synthetic windows use dispersion and Fourier summaries. The UCI HAR study uses the published subject split and treats laying as the target activity.

## Related real-data experiment

Dataset source and audit record: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'rows': 10299, 'features': 561, 'class_counts': [8355, 1944], 'train_counts': [5945, 1407], 'test_counts': [2410, 537], 'original_missing': 0, 'experiment_missing': 0, 'subjects_train': 21, 'subjects_test': 9}

| Metric | Baseline | Proposed |
|---|---:|---:|
| accuracy | 0.596539 | 1 |
| precision | 0.18714 | 1 |
| recall | 0.363128 | 1 |
| f1 | 0.246992 | 1 |
| roc_auc | 0.522591 | 1 |
| average_precision | 0.187891 | 1 |
| train_auc | 0.505741 | 1 |
| train_seconds | 0.0139079 | 3.16577 |
| cpu_seconds | 0.015625 | 3.15625 |
| batch_inference_seconds | 0.00138596 | 0.0513947 |
| post_fit_rss_mib | 219.426 | 265.328 |
| process_peak_mib | 273.531 | 277.488 |

Confusion matrices in TN/FP and FN/TP order: [[1563, 847], [342, 195]] → [[2410, 0], [0, 537]].
F1 change: +0.753 absolute. ROC-AUC change: +0.477 absolute.
False positives change by -847. False negatives change by -342.
Train minus holdout AUC: -0.017 baseline and +0.000 proposed. A larger positive gap is consistent with overfitting and can also reflect distribution shift.
Baseline: Pipeline(steps=[('simpleimputer', SimpleImputer()),
                ('standardscaler', StandardScaler()),
                ('logisticregression',
                 LogisticRegression(C=1, class_weight='balanced',
                                    max_iter=1000))])
Proposed: HistGradientBoostingClassifier(class_weight='balanced', l2_regularization=1,
                               max_leaf_nodes=15, min_samples_leaf=25,
                               random_state=42)

## Limitations

This experiment tests window-feature enrichment and a nonlinear detector as a combined intervention. It cannot attribute improvement to either intervention individually or reproduce MELODY’s hybrid architecture, operational anomalies, or streaming evaluation.
All results come from one fixed split. Feature-value slices in the JSON are exploratory subgroup diagnostics. Missing feature-0 values are excluded from those slices. They do not establish fairness. Relative changes are available for every comparable score in JSON. Timings use one local CPU thread and batch inference averages seven calls. Peak memory is cumulative process working set. Cloud charge was $0 and energy was not measured.

Reproduce from the project root with python evaluate.py F670 real.

[Saved metrics](real.json) · [Training code](../evaluate.py)
