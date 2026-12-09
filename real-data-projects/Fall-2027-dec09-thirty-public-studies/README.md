# Public-data companion studies

Each row represents one experiment. The lighter baseline and the neural model use the same held-out observations. Both are tuned on validation data.

| Professor | Study | Metric | Linear baseline | Boosted trees | Neural model |
|---|---|---|---:|---:|---:|
| Sharma Chakravarthy | [Image triage for streamed frames](F400/README.md) | F1 | 0.917 |  | 0.951 |
| Gautam Das | [Session conversion ranking](F401/README.md) | F1 | 0.306 |  | 0.316 |
| Manfred Huber | [Walking recognition with limited labels](F403/README.md) | F1 | 0.930 |  | 0.914 |
| Chengkai Li | [Political topic detection on held-out Usenet posts](F404/README.md) | F1 | 0.311 |  | 0.262 |
| Patrick Breheny | [Regularized prediction of final mathematics grades](F405/README.md) | RMSE | 4.471 | 4.978 | 5.023 |
| Joseph Cavanaugh | [School transfer for student outcome models](F406/README.md) | F1 | 0.750 | 0.773 | 0.773 |
| Derek Aguiar | [CT organ recognition under test-time noise](F407/README.md) | F1 | 0.167 |  | 0.580 |
| Shiri Dori-Hacohen | [Recognition of a debate-heavy topic in discussion archives](F408/README.md) | F1 | 0.486 |  | 0.412 |
| Suining He | [Next-hour bike demand under a chronological split](F409/README.md) | RMSE | 209.692 | 133.412 | 131.205 |
| Sheida Nabavi | [Histology tissue classification with occluded patches](F411/README.md) | F1 | 0.935 |  | 0.936 |
| Dongjin Song | [Gas identification from steady-state features during sensor aging](F412/README.md) | F1 | 0.086 | 0.812 | 0.408 |
| James Clause | [Predict average lighting demand over one hour](F415/README.md) | RMSE | 3.334 | 3.189 | 3.243 |
| Guoquan Huang | [Recognize standing using gyroscope features alone](F417/README.md) | F1 | 0.697 |  | 0.759 |
| Christopher Rasmussen | [Identify shirts under test-time pixel noise](F419/README.md) | F1 | 0.379 |  | 0.322 |
| Kelly Caine | [Distinguish lying from other stationary postures](F422/README.md) | F1 | 0.992 |  | 0.962 |
| Siyu Huang | [Retinal severity recognition under pixel noise](F426/README.md) | F1 | 0.460 |  | 0.441 |
| Nianyi Li | [Transfer dominant forest-cover recognition across wilderness areas](F429/README.md) | F1 | 0.757 | 0.681 | 0.745 |
| Feng Luo | [Recognize ST–T findings from limb-lead morphology](F432/README.md) | F1 | 0.710 | 0.730 | 0.731 |
| Abolfazl Razi | [Gas recognition under drift using transient response features](F433/README.md) | F1 | 0.862 | 0.505 | 0.663 |
| Jacob Sorber | [Predict high lighting demand from earlier measurements](F435/README.md) | F1 | 0.102 | 0.276 | 0.269 |
| Morteza Hashemi | [Upstairs activity recognition using acceleration-derived features](F440/README.md) | F1 | 0.837 |  | 0.868 |
| Ashok Samal | [Visual category recognition with an occluded region](F445/README.md) | F1 | 0.969 |  | 0.966 |
| Hongfeng Yu | [Two-hour outdoor temperature forecasting](F448/README.md) | RMSE | 1.179 | 2.644 | 1.171 |
| Jieyang Chen | [CT image recognition after downsampling](F453/README.md) | F1 | 0.410 |  | 0.544 |
| Sina Khanmohammadi | [Recover recorded atrial fibrillation from ECG timing descriptors](F462/README.md) | F1 | 0.808 | 0.826 | 0.800 |
| Amy McGovern | [Detect high rental demand using historical weather and calendar data](F465/README.md) | F1 | 0.604 | 0.829 | 0.834 |
| Nirmalya Roy | [Classify stair descent among walking activities](F519/README.md) | F1 | 0.954 |  | 0.885 |
| Tianyang Wang | [Rare-class sensor recognition with limited positive labels](F532/README.md) | F1 | 0.658 | 0.433 | 0.544 |
| Naphtali Rishe | [House value regression across latitude bands](F540/README.md) | RMSE | 0.779 | 1.038 | 1.112 |
| Ionut Cardei | [Identify chronic absence risk with school transfer](F590/README.md) | F1 | 0.407 | 0.414 | 0.421 |

[Download the consolidated results](results.csv). Each study links to its full metrics, dataset details, and research references.

Run all experiments with python run_batch.py, or use python train.py followed by the lead ID for a single run. Run python tree_baseline.py to reproduce the additional tabular comparisons. The data loaders expect the datasets directory alongside real-data-projects.

These are original public-data experiments motivated by the cited works. Several use proxy tasks, as described in the linked reports. Model selection used validation data, with one final held-out split per study.

## Running a study

Install the dependencies with `python -m pip install -r requirements.txt`. Place the files identified in the study report and `metrics.json` under the repository's `datasets/` directory, or set `PORTFOLIO_DATA_DIR` to their parent directory. See `data.py` and the active loader for the expected filenames and layout. Use `python train.py LEAD_ID` with the ID from the study's folder name.
