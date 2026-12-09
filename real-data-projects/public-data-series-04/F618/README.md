# Changyou Chen (F618)
University at Buffalo

## Selected paper

[Zero-Shot Learning via Class-Conditioned Deep Generative Models](https://ojs.aaai.org/index.php/AAAI/article/view/11600)

The paper uses class-conditioned generation to supply training features for unseen classes by transferring class semantics. I chose generation over the contrastive batch-size and unnormalized-density papers because it gives a controlled augmentation experiment.

## Experiment design

Both logistic models see the same 20 labeled positives and all training negatives. The proposed version adds 160 diagonal Gaussian samples fitted solely to those 20 positives. The real benchmark is digit 9 versus other handwritten digits.

## Related real-data experiment

Dataset source and audit record: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html', 'rows': 1797, 'features': 64, 'class_counts': [1617, 180], 'train_counts': [1212, 135], 'test_counts': [405, 45], 'original_missing': 0, 'experiment_missing': 0, 'subjects_train': None, 'subjects_test': None}

| Metric | Baseline | Proposed |
|---|---:|---:|
| accuracy | 0.975556 | 0.98 |
| precision | 0.925 | 0.909091 |
| recall | 0.822222 | 0.888889 |
| f1 | 0.870588 | 0.898876 |
| roc_auc | 0.989191 | 0.989136 |
| average_precision | 0.951225 | 0.955384 |
| train_auc | 0.994719 | 0.99596 |
| train_seconds | 0.016861 | 0.0142177 |
| cpu_seconds | 0.015625 | 0.015625 |
| batch_inference_seconds | 0.00114033 | 0.0009317 |
| post_fit_rss_mib | 134.16 | 134.418 |
| process_peak_mib | 134.164 | 135.785 |

Confusion matrices in TN/FP and FN/TP order: [[402, 3], [8, 37]] → [[401, 4], [5, 40]].
F1 change: +0.028 absolute. ROC-AUC change: -0.000 absolute.
False positives change by +1. False negatives change by -3.
Train minus holdout AUC: +0.006 baseline and +0.007 proposed. A larger positive gap is consistent with overfitting and can also reflect distribution shift.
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

This is few-shot augmentation. It does not test zero-shot semantic transfer. Independent features can lose pixel structure and produce unrealistic synthetic digits.
All results come from one fixed split. Feature-value slices in the JSON are exploratory subgroup diagnostics. Missing feature-0 values are excluded from those slices. They do not establish fairness. Relative changes are available for every comparable score in JSON. Timings use one local CPU thread and batch inference averages seven calls. Peak memory is cumulative process working set. Cloud charge was $0 and energy was not measured.

Reproduce from the project root with python evaluate.py F618 real.

[Saved metrics](real.json) · [Training code](../evaluate.py)
