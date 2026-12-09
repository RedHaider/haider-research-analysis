# Varun Chandola (F617)
University at Buffalo

## Selected paper

[INCAD](https://arxiv.org/abs/1911.00184)

INCAD jointly models clusters and unusual observations on a stream, motivated by unknown cluster counts and brittle arbitrary thresholds. I selected it over the two large-deviations alternatives because heterogeneous normal groups are directly testable.

## Experiment design

Global squared z-score vs Isolation Forest fitted only on normal examples. Both use a training-normal 95th-percentile alert cutoff. Synthetic perturbations vary dispersion across normal modes. The real benchmark treats digit 9 as a novel class and uses other digits as normal.

## Related real-data experiment

Dataset source and audit record: {'source': 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html', 'rows': 1797, 'features': 64, 'class_counts': [1617, 180], 'train_counts': [1212, 135], 'test_counts': [405, 45], 'original_missing': 0, 'experiment_missing': 0, 'subjects_train': None, 'subjects_test': None}

| Metric | Baseline | Proposed |
|---|---:|---:|
| accuracy | 0.864444 | 0.851111 |
| precision | 0.1 | 0.133333 |
| recall | 0.0444444 | 0.0888889 |
| f1 | 0.0615385 | 0.106667 |
| roc_auc | 0.56439 | 0.716598 |
| average_precision | 0.110813 | 0.167428 |
| train_auc | 0.475816 | 0.678536 |
| train_seconds | 0.0019279 | 0.281162 |
| cpu_seconds | 0 | 0.28125 |
| batch_inference_seconds | 0.000101386 | 0.016555 |
| post_fit_rss_mib | 133.539 | 136.066 |
| process_peak_mib | 133.543 | 136.07 |

Confusion matrices in TN/FP and FN/TP order: [[387, 18], [43, 2]] → [[379, 26], [41, 4]].
F1 change: +0.045 absolute. ROC-AUC change: +0.152 absolute.
False positives change by +8. False negatives change by -2.
Train minus holdout AUC: -0.089 baseline and -0.038 proposed. A larger positive gap is consistent with overfitting and can also reflect distribution shift.
Baseline: Mean squared feature z-score
Proposed: IsolationForest(n_estimators=150, n_jobs=1, random_state=42)

## Limitations

Digit novelty is a proxy. A random holdout cannot validate streaming adaptation or reproduce INCAD’s probabilistic thresholding.
All results come from one fixed split. Feature-value slices in the JSON are exploratory subgroup diagnostics. Missing feature-0 values are excluded from those slices. They do not establish fairness. Relative changes are available for every comparable score in JSON. Timings use one local CPU thread and batch inference averages seven calls. Peak memory is cumulative process working set. Cloud charge was $0 and energy was not measured.

Reproduce from the project root with python evaluate.py F617 real.

[Saved metrics](real.json) · [Training code](../evaluate.py)
