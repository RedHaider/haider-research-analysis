# Shichao Pei (F651)
University of Massachusetts Boston

## Selected paper

[Positive-Unlabeled Learning with Adversarial Data Augmentation for Knowledge Graph Completion](https://www.ijcai.org/proceedings/2022/312)

The paper addresses the ambiguity of unobserved graph triples by positive-unlabeled learning and adversarial augmentation. I selected it over black-box GNN and continual few-shot papers because label incompleteness can be tested independently.

## Experiment design

Only one quarter of training positives are revealed. Compare a logistic model that treats all unlabeled rows as negative with a 15-model bagging ensemble that repeatedly samples unlabeled rows at 3:1 relative to revealed positives. The real study masks labels on Wisconsin Diagnostic Breast Cancer measurements.

## Related real-data experiment

Dataset source and audit record: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html', 'rows': 569, 'features': 30, 'class_counts': [357, 212], 'train_counts': [267, 159], 'test_counts': [90, 53], 'original_missing': 0, 'experiment_missing': 0, 'subjects_train': None, 'subjects_test': None}

| Metric | Baseline | Proposed |
|---|---:|---:|
| accuracy | 0.825175 | 0.853147 |
| precision | 0.966667 | 0.944444 |
| recall | 0.54717 | 0.641509 |
| f1 | 0.698795 | 0.764045 |
| roc_auc | 0.933543 | 0.963522 |
| average_precision | 0.900724 | 0.938197 |
| train_auc | 0.946623 | 0.965656 |
| train_seconds | 0.0128547 | 0.0921717 |
| cpu_seconds | 0 | 0.09375 |
| batch_inference_seconds | 0.0006321 | 0.00876201 |
| post_fit_rss_mib | 130.316 | 130.66 |
| process_peak_mib | 130.32 | 130.664 |

Confusion matrices in TN/FP and FN/TP order: [[89, 1], [24, 29]] → [[88, 2], [19, 34]].
F1 change: +0.065 absolute. ROC-AUC change: +0.030 absolute.
False positives change by +1. False negatives change by -5.
Train minus holdout AUC: +0.013 baseline and +0.002 proposed. A larger positive gap is consistent with overfitting and can also reflect distribution shift.
Baseline: 1 balanced logistic models, C=1
Proposed: 15 balanced logistic models, C=1

## Limitations

This tabular experiment isolates weak supervision. It does not evaluate knowledge graph completion or adversarial generation. Uniform random label revelation is optimistic for many real datasets.
All results come from one fixed split. Feature-value slices in the JSON are exploratory subgroup diagnostics. Missing feature-0 values are excluded from those slices. They do not establish fairness. Relative changes are available for every comparable score in JSON. Timings use one local CPU thread and batch inference averages seven calls. Peak memory is cumulative process working set. Cloud charge was $0 and energy was not measured.

Reproduce from the project root with python evaluate.py F651 real.

[Saved metrics](real.json) · [Training code](../evaluate.py)
