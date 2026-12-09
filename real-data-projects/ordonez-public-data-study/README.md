# Carlos Ordonez · University of Houston · F671

## Paper selection

[Extending ER Models to Capture Database Transformations to Build Data Sets for Data Mining](https://www2.cs.uh.edu/~ordonez/pdfwww/w-2014-DKE-erdm.pdf) is the basis. It represents source tables and SQL transformations as distinct entities, distinguishes joins from aggregations, and illustrates the representation with the AdventureWorks case study. Its evidence is a database case study. It does not provide a held-out predictive baseline for the experiments below, and quantifying developer effort and reuse remains future work in the paper.

[Data Mining Algorithms as a Service in the Cloud](https://www2.cs.uh.edu/~ordonez/pdfwww/w-2013-SIGMOD-dmcloud-demo.pdf) focuses on execution and transfer of relational model outputs. [Programming Languages in Data Science](https://www2.cs.uh.edu/~ordonez/pdfwww/w-2021-BIGDATA-dsscmp.pdf) compares Python, R, and SQL from a database perspective. The ER paper offers a more direct link to auditable data preparation and an experiment that isolates feature engineering.

## Related real-data experiment

The [UCI Online Shoppers Purchasing Intention dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) contains 12,330 sessions. PageValues is excluded because its construction incorporates historical transaction value and its prediction-time availability would need proof. Exact duplicate records are removed after exclusion, leaving 12,205 rows, including 1,908 purchases and 10,297 non-purchases. This yields 74 predictors after one-hot encoding and zero missing values. The published data provides session-level summaries. The prediction horizon is session-level and early-session performance is untested. Both models use the same stratified 75/25 split of 3,052 test rows and a 0.5 threshold. One-hot vocabulary is built from the observed full dataset without using labels. A deployment study should fit it on training rows alone and handle unseen categories.

The baseline is class-balanced standardized logistic regression. The proposed histogram gradient boosting model has 200 iterations, at most 15 leaves per tree, minimum 30 observations per leaf, learning rate 0.06 and L2 regularization 1. F1 rises from 0.399 to 0.418 (+4.9% relative) and ROC-AUC from 0.745 to 0.783 (+5.1% relative). False positives fall from 996 to 808, while false negatives rise from 110 to 137 and recall falls from 76.9% to 71.3%. Nonlinear interactions may explain the gain, but this run does not isolate them. Training AUC is 0.890 versus test AUC 0.783, a larger gap than the baseline and evidence of potential overfit. Returning visitors have lower test F1 than the pooled group of other visitors. This comparison is descriptive, and there are no demographic fairness claims. One storefront, class imbalance, absence of exact session timestamps and a random split limit external and temporal generalization.

## Reproduce and inspect

Run with Python 3.10 and scikit-learn 1.7.2, pandas, NumPy, psutil and threadpoolctl.

- python evaluate.py real path-to-online_shoppers_intention.csv

real-metrics.json contains all classification metrics, confusion matrices in TN/FP and FN/TP order, timing, memory, dataset identity and relative changes. CPU training time at zero is below timer resolution. Inference timing is the average of 15 predictions over the full test batch. Peak working set is process-wide and cumulative, and post-fit RSS includes dependencies and data. Local CPU use incurred no cloud charge. Electricity use was not measured. Wall-clock comparisons are descriptive single-run measurements. The real-data model is slower in both training and inference.

[Saved metrics](real-metrics.json) · [Training code](evaluate.py)

Install the dependencies in `requirements.txt` before running the study.
