# Oliver Kennedy (F625)
University at Buffalo

## Selected paper

[The Right Tool for the Job: Data-Centric Workflows in Vizier](https://odin.cse.buffalo.edu/papers/2022/IEEE-DEB-Vizier.pdf)

Vizier tracks transformations and provenance across interaction modes. I chose it over query-answer parameter learning and DataSense because preprocessing lineage makes the downstream effect of a cleaning decision measurable.

## Experiment design

Median imputation with or without missingness indicators, using the same logistic classifier. Both datasets receive a seeded masking stress test with probabilities 30% for positives and 10% for negatives. Real measurements are Wisconsin Diagnostic Breast Cancer features.

## Related real-data experiment

Dataset source and audit record: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html', 'rows': 569, 'features': 30, 'class_counts': [357, 212], 'train_counts': [267, 159], 'test_counts': [90, 53], 'original_missing': 0, 'experiment_missing': 2959, 'subjects_train': None, 'subjects_test': None}

| Metric | Baseline | Proposed |
|---|---:|---:|
| accuracy | 0.972028 | 0.986014 |
| precision | 0.945455 | 1 |
| recall | 0.981132 | 0.962264 |
| f1 | 0.962963 | 0.980769 |
| roc_auc | 0.997904 | 1 |
| average_precision | 0.996593 | 1 |
| train_auc | 0.997904 | 1 |
| train_seconds | 0.0160832 | 0.0100576 |
| cpu_seconds | 0.015625 | 0.015625 |
| batch_inference_seconds | 0.000635971 | 0.00107704 |
| post_fit_rss_mib | 129.84 | 130.344 |
| process_peak_mib | 129.844 | 130.348 |

Confusion matrices in TN/FP and FN/TP order: [[87, 3], [1, 52]] → [[90, 0], [2, 51]].
F1 change: +0.018 absolute. ROC-AUC change: +0.002 absolute.
False positives change by -3. False negatives change by +1.
Train minus holdout AUC: +0.000 baseline and +0.000 proposed. A larger positive gap is consistent with overfitting and can also reflect distribution shift.
Baseline: Pipeline(steps=[('simpleimputer', SimpleImputer()),
                ('standardscaler', StandardScaler()),
                ('logisticregression',
                 LogisticRegression(C=1, class_weight='balanced',
                                    max_iter=1000))])
Proposed: Pipeline(steps=[('simpleimputer', SimpleImputer(add_indicator=True)),
                ('standardscaler', StandardScaler()),
                ('logisticregression',
                 LogisticRegression(C=1, class_weight='balanced',
                                    max_iter=1000))])

## Limitations

Masking explicitly depends on ground-truth class and therefore creates artificial predictive signal. This is a controlled stress test of missingness provenance. Any gain cannot establish clinical utility or naturally occurring missingness performance.
All results come from one fixed split. Feature-value slices in the JSON are exploratory subgroup diagnostics. Missing feature-0 values are excluded from those slices. They do not establish fairness. Relative changes are available for every comparable score in JSON. Timings use one local CPU thread and batch inference averages seven calls. Peak memory is cumulative process working set. Cloud charge was $0 and energy was not measured.

Reproduce from the project root with python evaluate.py F625 real.

[Saved metrics](real.json) · [Training code](../evaluate.py)
