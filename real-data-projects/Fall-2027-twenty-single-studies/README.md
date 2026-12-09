# Public-data companion studies

Each row represents one experiment. The lighter baseline and the neural model use the same held-out observations. Both are tuned on validation data.

| Professor | Study | Metric | Baseline | Neural model |
|---|---|---|---:|---:|
| Sujoy Sikdar | [Seasonal purchase ranking](F550/README.md) | F1 | 0.421 | 0.417 |
| Shiqi Zhang | [Text classification under length shift](F552/README.md) | F1 | 0.903 | 0.761 |
| Tuhin Chakrabarty | [Classification with reduced lexical evidence](F554/README.md) | F1 | 0.895 | 0.855 |
| Paul Fodor | [How far can surface patterns classify text?](F556/README.md) | F1 | 0.920 | 0.885 |
| Zhaozheng Yin | [Breast ultrasound classification with a missing image region](F557/README.md) | F1 | 0.847 | 0.854 |
| Steven Skiena | [Classification from a message prefix](F558/README.md) | F1 | 0.800 | 0.712 |
| Mark Zhao | [Purchase prediction across visitor types](F559/README.md) | F1 | 0.313 | 0.331 |
| Alvaro Velasquez | [Digit recognition with an occluded corner](F560/README.md) | F1 | 0.978 | 0.966 |
| Hui Guan | [Text classification from partial messages](F561/README.md) | F1 | 0.924 | 0.906 |
| David Jensen | [Ultrasound prediction under changes in image quality](F563/README.md) | F1 | 0.756 | 0.853 |
| Cameron Musco | [Prediction of masked pixels from neighboring observations](F564/README.md) | RMSE | 0.200 | 0.241 |
| Scott Niekum | [Walking recognition with incomplete inertial inputs](F565/README.md) | F1 | 0.938 | 0.959 |
| Parisa Kordjamshidi | [Classification after changing word order](F568/README.md) | F1 | 0.946 | 0.888 |
| Karthik Nandakumar | [Breast ultrasound under downsampling](F571/README.md) | F1 | 0.851 | 0.857 |
| Arun Ross | [Gas classification across chronological batches](F572/README.md) | F1 | 0.885 | 0.862 |
| Barbara Di Eugenio | [Normal-label prediction on patient-disjoint ECG features](F573/README.md) | F1 | 0.844 | 0.841 |
| Jason Wiese | [Detection of lying versus other observed activities](F581/README.md) | F1 | 0.997 | 0.996 |
| Trevor Cohen | [Classification with a strict token budget](F582/README.md) | F1 | 0.634 | 0.602 |
| Alessandro Roncone | [Activity recognition when consecutive features are unavailable](F584/README.md) | F1 | 0.850 | 0.850 |
| Tamara Sumner | [Forecasting the near-term mean of indoor humidity](F586/README.md) | RMSE | 3.038 | 3.712 |

## Run locally

From this directory, run python train.py F550 with the desired lead ID. The table links to each study's protocol and saved metrics. Install the dependencies in requirements.txt in a Python environment. The loader expects the project-level datasets directory two levels above this folder.

| Input | Location relative to datasets |
|---|---|
| UCI SMS Spam Collection | uci-sms-228.zip |
| UCI Smartphone HAR | uci-har-240.zip |
| UCI Online Shoppers | uci-468-shoppers/online_shoppers_intention.csv |
| BreastMNIST | medmnist/breastmnist.npz |
| UCI Gas Sensor Array Drift | gas-sensor-drift.zip |
| PTB-XL feature table and record metadata | ptbxl-features.csv and ptbxl-records.csv |
| UCI Appliances Energy | appliances-energy.csv |
| Handwritten digits | Provided by scikit-learn |

The individual reports link the data sources and describe the split and task. In these runs, the neural models were trained on CPU and selection used validation data only.

## Running a study

Install the dependencies with `python -m pip install -r requirements.txt`. Place the files identified in the study report and `metrics.json` under the repository's `datasets/` directory, or set `PORTFOLIO_DATA_DIR` to their parent directory. See `data.py` and the active loader for the expected filenames and layout. Use `python train.py LEAD_ID` with the ID from the study's folder name.
