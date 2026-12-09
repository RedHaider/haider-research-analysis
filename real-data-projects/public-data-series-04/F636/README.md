# Nick Cheney (F636)
University of Vermont

## Selected paper

[Estimating Biomechanical Time-Series with Wearable Sensors](https://doi.org/10.3390/s19235227)

The review surveys ML methods that infer biomechanical variables from wearables. I chose it over the childhood mental health and evolutionary co-optimization papers because inertial-window features can be evaluated across people.

## Experiment design

Class-balanced logistic regression compares channel means with added variability and frequency features on synthetic inertial windows. Real UCI HAR predicts laying versus the other five activities on the original disjoint subject split. Three summary predictors are compared with all 561 released predictors.

## Related real-data experiment

Dataset source and audit record: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'rows': 10299, 'features': 561, 'class_counts': [8355, 1944], 'train_counts': [5945, 1407], 'test_counts': [2410, 537], 'original_missing': 0, 'experiment_missing': 0, 'subjects_train': 21, 'subjects_test': 9}

| Metric | Baseline | Proposed |
|---|---:|---:|
| accuracy | 0.596539 | 0.999661 |
| precision | 0.18714 | 0.998141 |
| recall | 0.363128 | 1 |
| f1 | 0.246992 | 0.99907 |
| roc_auc | 0.522591 | 1 |
| average_precision | 0.187891 | 1 |
| train_auc | 0.505741 | 1 |
| train_seconds | 0.0271649 | 0.423407 |
| cpu_seconds | 0.015625 | 0.40625 |
| batch_inference_seconds | 0.00183113 | 0.0423734 |
| post_fit_rss_mib | 219.461 | 263.801 |
| process_peak_mib | 273.297 | 330.652 |

Confusion matrices in TN/FP and FN/TP order: [[1563, 847], [342, 195]] → [[2409, 1], [0, 537]].
F1 change: +0.752 absolute. ROC-AUC change: +0.477 absolute.
False positives change by -846. False negatives change by -342.
Train minus holdout AUC: -0.017 baseline and +0.000 proposed. A larger positive gap is consistent with overfitting and can also reflect distribution shift.
Baseline: Pipeline(steps=[('simpleimputer', SimpleImputer()),
                ('standardscaler', StandardScaler()),
                ('logisticregression',
                 LogisticRegression(C=1, class_weight='balanced',
                                    max_iter=1000))])
Proposed: Pipeline(steps=[('simpleimputer', SimpleImputer()),
                ('standardscaler', StandardScaler()),
                ('logisticregression',
                 LogisticRegression(C=1, class_weight='balanced',
                                    max_iter=1000))])

## Limitations

HAR activity is a proxy for biomechanical estimation. The real comparison changes feature count and family at once. The dataset reflects controlled activities and waist-mounted phones.
All results come from one fixed split. Feature-value slices in the JSON are exploratory subgroup diagnostics. Missing feature-0 values are excluded from those slices. They do not establish fairness. Relative changes are available for every comparable score in JSON. Timings use one local CPU thread and batch inference averages seven calls. Peak memory is cumulative process working set. Cloud charge was $0 and energy was not measured.

Reproduce from the project root with python evaluate.py F636 real.

[Saved metrics](real.json) · [Training code](../evaluate.py)
