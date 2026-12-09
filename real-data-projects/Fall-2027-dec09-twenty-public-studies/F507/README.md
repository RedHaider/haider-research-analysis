# T-shirt recognition with test-only noise

Tejas Gokhale · F507

## Research connection

The selected paper motivates robustness beyond standard recognition. Train on clean Fashion-MNIST and apply seeded noise only to test images. Semantic reasoning is outside scope.

Selected reference — [Towards robust visual understanding: A paradigm shift in computer vision from recognition to reasoning](https://doi.org/10.1002/aaai.12194)

Other papers listed in the tracker

- [Vision beyond Pixels: Visual Reasoning via Blocksworld Abstractions](https://doi.org/10.24963/ijcai.2019/907)
- [TripletCLIP: Improving Compositional Reasoning of CLIP via Synthetic Vision-Language Negatives](https://papers.nips.cc/paper_files/paper/2024/hash/39781da4b5d05bc2908ce08e43bc6404-Abstract-Conference.html)

## Dataset and split

[Public data source](https://github.com/zalandoresearch/fashion-mnist)

8,200 examples and 784 model inputs. The experiment contained 0 missing values before training-set mean imputation and 0 afterward.

| Partition | Rows | Negative / positive |
|---|---:|---|
| train | 5100 | 4608 / 492 |
| validation | 1300 | 1171 / 129 |
| test | 1800 | 1622 / 178 |

## Evaluation

The baseline regularization is selected from 0.1, 1, and 10. The neural checkpoint is selected using validation average precision for binary classification or validation MSE for regression. For classification, each model's F1 threshold is selected on validation data. Test data remain outside tuning.

| Metric | Baseline | Neural model | Relative change |
|---|---:|---:|---:|
| f1 | 0.76536 | 0.70186 | -8.30% |
| precision | 0.76111 | 0.78472 | +3.10% |
| recall | 0.76966 | 0.63483 | -17.52% |
| accuracy | 0.95333 | 0.94667 | -0.70% |
| auroc | 0.97527 | 0.95793 | -1.78% |
| average_precision | 0.83304 | 0.73532 | -11.73% |
| brier | 0.049542 | 0.063383 | +27.94% |
| parameters | 785 | 1.2979e+05 | |
| training_seconds | 2.6107 | 156.62 | |
| cpu_seconds | 2.6094 | 151.8 | |
| batch_inference_seconds | 0.013876 | 1.3674 | |
| post_fit_rss_mib | 291.52 | 448.25 | |
| process_peak_mib | 404 | 497.2 | |

Confusion matrices are ordered as TN/FP, FN/TP. They change from [[1579, 43], [41, 137]] to [[1591, 31], [65, 113]]. The neural model changes false positives by -12 and false negatives by +24.
Validation-selected thresholds are 0.750 and 0.775.

Train, validation and test F1 for the baseline are 0.835, 0.770 and 0.765. The corresponding neural scores are 0.765, 0.755 and 0.702. Train-to-test deterioration may reflect overfitting, cohort shift, or both.

This is a single benchmark split. Its sample composition limits generalization. No subgroup fairness, external-site validation, or causal model comparison follows from these scores.

## Reproduce

`python train.py F507` from the collection root. Read [metrics.json](metrics.json) for exact settings, full scores and source hashes. Inputs are loaded from the project data directory.

Each run uses one CPU thread. Training time includes tuning and checkpoint selection. Inference timing is the average of five complete test batches. Host contention can affect timings. Peak memory is cumulative process working set through fit. Cloud cost was zero. Electricity was unmeasured.
