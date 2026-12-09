# Kaiyi Ji (F623)
University at Buffalo

## Selected paper

[Bilevel Optimization: Convergence Analysis and Enhanced Design](https://arxiv.org/abs/2010.07962)

The paper compares approximate implicit and iterative differentiation and proposes stochastic hypergradient estimation. I selected its inner-training and outer-validation structure over the later faster-algorithm paper and contrastive study for an auditable small-data experiment.

## Experiment design

Fixed C=1 logistic regression vs a six-value C search using four stratified cross-validation folds inside the training split. The final holdout is untouched during selection. Real data is the UCI Wine chemical assay benchmark, identifying class 0.

## Related real-data experiment

Dataset source and audit record: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html', 'rows': 178, 'features': 13, 'class_counts': [119, 59], 'train_counts': [89, 44], 'test_counts': [30, 15], 'original_missing': 0, 'experiment_missing': 0, 'subjects_train': None, 'subjects_test': None}

| Metric | Baseline | Proposed |
|---|---:|---:|
| accuracy | 0.977778 | 0.977778 |
| precision | 0.9375 | 0.9375 |
| recall | 1 | 1 |
| f1 | 0.967742 | 0.967742 |
| roc_auc | 1 | 0.993333 |
| average_precision | 1 | 0.986627 |
| train_auc | 1 | 0.999745 |
| train_seconds | 0.0123459 | 0.263795 |
| cpu_seconds | 0 | 0.265625 |
| batch_inference_seconds | 0.000808143 | 0.000690043 |
| post_fit_rss_mib | 129.324 | 129.941 |
| process_peak_mib | 129.328 | 129.945 |

Confusion matrices in TN/FP and FN/TP order: [[29, 1], [0, 15]] → [[29, 1], [0, 15]].
F1 change: +0.000 absolute. ROC-AUC change: -0.007 absolute.
False positives change by +0. False negatives change by +0.
Train minus holdout AUC: +0.000 baseline and +0.006 proposed. A larger positive gap is consistent with overfitting and can also reflect distribution shift.
Baseline: Pipeline(steps=[('simpleimputer', SimpleImputer()),
                ('standardscaler', StandardScaler()),
                ('logisticregression',
                 LogisticRegression(C=1, class_weight='balanced',
                                    max_iter=1000))])
Proposed: GridSearchCV(cv=StratifiedKFold(n_splits=4, random_state=42, shuffle=True),
             estimator=Pipeline(steps=[('simpleimputer', SimpleImputer()),
                                       ('standardscaler', StandardScaler()),
                                       ('logisticregression',
                                        LogisticRegression(C=1,
                                                           class_weight='balanced',
                                                           max_iter=1000))]),
             n_jobs=1,
             param_grid={'logisticregression__C': [0.001, 0.01, 0.1, 1, 10,
                                                   100]},
             scoring='roc_auc'){'logisticregression__C': 0.1}

## Limitations

Discrete search illustrates the two objectives. It does not implement hypergradients or test the paper’s convergence claims. Wine is small and sampling variance can dominate.
All results come from one fixed split. Feature-value slices in the JSON are exploratory subgroup diagnostics. Missing feature-0 values are excluded from those slices. They do not establish fairness. Relative changes are available for every comparable score in JSON. Timings use one local CPU thread and batch inference averages seven calls. Peak memory is cumulative process working set. Cloud charge was $0 and energy was not measured.

Reproduce from the project root with python evaluate.py F623 real.

[Saved metrics](real.json) · [Training code](../evaluate.py)
