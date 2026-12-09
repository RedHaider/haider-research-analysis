# Colleen Josephson (F683)

## Paper selection

[Greenhouse Sensing using Chirp-Based VLC](https://escholarship.org/content/qt1vd5r94c/qt1vd5r94c.pdf)

The demo connects low-power greenhouse observations with an optical downlink. The other tracked items address soil tags and broader sensing systems. I chose the greenhouse work to motivate robustness to incomplete readings.

## Original experiments

Compare linear and residual classifiers under seeded feature loss using simulated sensor vectors and the official subject-held-out smartphone activity data. Feature masking is a link-loss proxy. It does not evaluate the radio or optical channel, battery life, or environmental accuracy.

## Three tracker references

- [Greenhouse Sensing using Chirp-Based VLC with a Solar Panel for Energy Harvesting and Data Downlink](https://doi.org/10.1145/3722572.3727931)
- [Towards Microbial Fuel Cell Powered Backscatter Tags for Low-Cost In-Ground Soil Moisture Sensing](https://doi.org/10.1145/3722572.3727929)
- [Unlocking Sustainable and Scalable Sensing Systems at the Far Edge](https://doi.org/10.1145/3714983.3714991)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones', 'notes': ['Published participant-disjoint split. Positive activity is laying', 'Simulated feature dropouts, replaced by train means and explicit indicators'], 'rows': 10299, 'input_columns': 1122, 'experiment_missing_cells': 1038402, 'missing_cells_after_preprocessing': 0, 'train_rows': 7352, 'validation_rows': 0, 'test_rows': 2947, 'class_counts': {'negative': 8355, 'positive': 1944}, 'train_class_counts': {'negative': 5945, 'positive': 1407}, 'test_class_counts': {'negative': 2410, 'positive': 537}, 'target_range': [0.0, 1.0], 'sha256': {'uci-har-240.zip': '2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| accuracy | 0.99932 | 0.99152 | -0.78% |
| precision | 1 | 0.99421 | -0.58% |
| recall | 0.99628 | 0.95903 | -3.74% |
| f1 | 0.99813 | 0.9763 | -2.19% |
| roc_auc | 1 | 0.99812 | -0.19% |
| average_precision | 1 | 0.99527 | -0.47% |
| brier | 0.00045838 | 0.0081157 | +1670.49% |
| parameters | 1123 | 5.1418e+05 | |
| training_seconds | 0.25568 | 19.451 | |
| cpu_seconds | 0.4375 | 22.734 | |
| batch_inference_seconds | 0.018161 | 0.057111 | |
| rss_mib | 225.76 | 345.36 | |
| cumulative_process_peak_mib | 395.21 | 395.21 | |

Confusion matrices in TN/FP and FN/TP order: [[2410, 0], [2, 535]] to [[2407, 3], [22, 515]]. False positives changed by +3. False negatives changed by +20.

Training cost was 76.1 times the baseline in wall time.
The deep model fell short on held-out F1 (0.9981 to 0.9763).
Train and held-out ROC_AUC were 1.0000 and 1.0000 for the baseline, and 1.0000 and 0.9981 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F683 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
