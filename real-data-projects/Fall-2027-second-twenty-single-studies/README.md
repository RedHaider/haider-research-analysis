# Public-data companion studies

Each row represents one experiment. The lighter baseline and the neural model use the same held-out observations. Both are tuned on validation data.

| Professor | Study | Metric | Baseline | Neural model |
|---|---|---|---:|---:|
| Sha Lai | [Clinical signal classification under a held-out patient split](F530/README.md) | F1 | 0.750 | 0.749 |
| Xingquan Zhu | [Two-hour mean appliance power forecast](F534/README.md) | RMSE | 49.771 | 47.155 |
| Yufei Tang | [Ultrasound classification under count noise](F536/README.md) | F1 | 0.759 | 0.854 |
| Hanqi Zhuang | [Ultrasound classification with fewer positive training examples](F538/README.md) | F1 | 0.862 | 0.844 |
| Giri Narasimhan | [Short-horizon dew-point forecast](F539/README.md) | RMSE | 0.434 | 0.503 |
| Kanad Ghose | [Atrial fibrillation label recognition from ECG summaries](F544/README.md) | F1 | 0.815 | 0.822 |
| Yincheng Jin | [Activity identification with reduced inertial feature availability](F548/README.md) | F1 | 0.922 | 0.923 |
| Adnan Siraj Rakin | [Gas sensor classification after batch drift](F549/README.md) | F1 | 0.752 | 0.700 |
| Benjie Wang | [Classification using punctuation and word-shape evidence](F587/README.md) | F1 | 0.911 | 0.932 |
| Mike Kirby | [Reconstruct a hidden pixel region in handwritten images](F594/README.md) | RMSE | 0.305 | 0.308 |
| Paul Rosen | [Purchase prediction on a hidden seasonal cohort](F596/README.md) | F1 | 0.410 | 0.372 |
| El Kindi Rezig | [Customer outcome prediction after field corruption](F597/README.md) | F1 | 0.316 | 0.288 |
| Wolfgang Banzhaf | [Short-horizon household lighting demand prediction](F604/README.md) | RMSE | 3.232 | 3.147 |
| Hae-Na Lee | [Text classification with punctuation removed](F605/README.md) | F1 | 0.917 | 0.925 |
| Steve Goddard | [Inertial recognition under block feature loss](F609/README.md) | F1 | 0.847 | 0.869 |
| Duc Tran | [Spatial recovery from sparse measurements](F647/README.md) | RMSE | 0.276 | 0.284 |
| Xiaolei Huang | [Classification on downsampled public ultrasound images](F657/README.md) | F1 | 0.851 | 0.857 |
| Toni Kazic | [Image pattern classification with simulated blur](F658/README.md) | F1 | 0.945 | 0.813 |
| Sen Lin | [Recovery of a center pixel under streak corruption](F668/README.md) | RMSE | 0.214 | 0.249 |
| Damla Turgut | [Ultrasound image classification with occlusion and noise](F703/README.md) | F1 | 0.725 | 0.848 |

## Reproduce the results

Install requirements.txt and run python train.py F544 from this directory. Replace F544 with any lead ID from studies.json. Run python tree_baseline.py to regenerate the additional tree comparisons. The dataset loaders resolve the project-level datasets directory. File digests and dataset source links are saved in the metrics files.

The project shares the baseline and neural training code across tasks. Dataset-specific targets, transformations, and holdouts are in batch_data.py. The tree comparator uses native handling of missing values, so its comparison also reflects a difference in preprocessing. In the Sha Lai benchmark, at least one logistic regularization candidate reached the iteration limit. The boosted-tree comparison is available in the same report.

## Running a study

Install the dependencies with `python -m pip install -r requirements.txt`. Place the files identified in the study report and `metrics.json` under the repository's `datasets/` directory, or set `PORTFOLIO_DATA_DIR` to their parent directory. See `data.py` and the active loader for the expected filenames and layout. Use `python train.py LEAD_ID` with the ID from the study's folder name.
