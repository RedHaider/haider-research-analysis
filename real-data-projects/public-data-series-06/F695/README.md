# Johnathan Mell (F695)

## Paper selection

[An Expert-Model and Machine Learning Hybrid Approach to Predicting Human-Agent Negotiation Outcomes](https://jtmell.com/about/publications/hybrid_journal.pdf)

The paper studies predicting negotiation outcomes across varied data. I chose it over the agent competition and repeated-negotiation design papers because it provides a prediction endpoint.

## Original experiments

Compare a residual classifier and logistic regression for simulated decisions and public shopping-session conversion. The real task approximates a behavioral outcome, without offers, counteroffers, expert rules or a validated negotiation model.

## Three tracker references

- [An expert-model and machine learning hybrid approach to predicting human-agent negotiation outcomes in varied data](https://doi.org/10.1007/s12193-021-00368-w)
- [Results of the First Annual Human-Agent League of the Automated Negotiating Agents Competition](https://doi.org/10.1145/3267851.3267907)
- [Human-Like Agents for Repeated Negotiation](https://doi.org/10.24963/ijcai.2017/754)

## Related real data

Dataset audit: {'source': 'https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset', 'notes': ['Session purchase outcome is a negotiation proxy. Drop PageValues and exact duplicates. One-hot vocabulary built without labels on observed categories before splitting.'], 'rows': 12205, 'input_columns': 74, 'experiment_missing_cells': 0, 'missing_cells_after_preprocessing': 0, 'train_rows': 9153, 'validation_rows': 0, 'test_rows': 3052, 'class_counts': {'negative': 10297, 'positive': 1908}, 'train_class_counts': {'negative': 7722, 'positive': 1431}, 'test_class_counts': {'negative': 2575, 'positive': 477}, 'target_range': [0.0, 1.0], 'sha256': {'online_shoppers_intention.csv': 'b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9'}}

| Metric | Baseline | Deep model | Relative change |
|---|---:|---:|---:|
| upper_quartile_log_loss | 1.157 | 1.6469 | +42.35% |
| accuracy | 0.84273 | 0.82274 | -2.37% |
| precision | 0.46154 | 0.31395 | -31.98% |
| recall | 0.037736 | 0.11321 | +200.00% |
| f1 | 0.069767 | 0.16641 | +138.52% |
| roc_auc | 0.74277 | 0.70998 | -4.41% |
| average_precision | 0.32393 | 0.27831 | -14.08% |
| brier | 0.11927 | 0.13601 | +14.03% |
| parameters | 75 | 3.1296e+05 | |
| training_seconds | 0.071203 | 18.861 | |
| cpu_seconds | 0.125 | 31.672 | |
| batch_inference_seconds | 0.0025362 | 0.058866 | |
| rss_mib | 271.53 | 345.51 | |
| cumulative_process_peak_mib | 284.68 | 345.52 | |

Confusion matrices in TN/FP and FN/TP order: [[2554, 21], [459, 18]] to [[2457, 118], [423, 54]]. False positives changed by +97. False negatives changed by -36.

Training cost was 264.9 times the baseline in wall time.
The deep model improved on held-out F1 (0.0698 to 0.1664).
Train and held-out ROC_AUC were 0.7589 and 0.7428 for the baseline, and 0.9228 and 0.7100 for the deep model. A larger deterioration on holdout is consistent with overfitting or a harder test distribution.
Baseline settings: {'C': 1, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': None, 'max_iter': 500, 'multi_class': 'deprecated', 'n_jobs': None, 'penalty': 'l2', 'random_state': None, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}
Deep settings: {'epochs': 15, 'batch_size_cap': 128, 'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.01}

Model architecture is saved in the metrics JSON.

## Reproduction and limits

Run python train.py F695 real. Fixed seeds, CPU PyTorch 2.7.1, two threads. Timings are single-run wall times and five-batch inference averages. Up to two independent runs shared the host, so timings can include CPU contention. Memory is cumulative process peak through fit. Cloud charge was zero. Electricity was unmeasured.
These experiments reuse a common training harness and use the project-specific target and split documented above. Several datasets are proxies for the domain discussed in the paper. Model capacity is tested against the selected baseline under one split. The design does not establish causal mechanisms, population fairness, or external validation. Use the class counts and confusion matrix to interpret class imbalance and error trade-offs.

[Saved metrics](real.json) · [Training code](../train.py)
