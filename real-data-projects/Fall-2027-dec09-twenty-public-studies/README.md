# Public-data companion studies

Each row represents one experiment. The lighter baseline and the neural model use the same held-out observations. Both are tuned on validation data.

| Professor | Study | Metric | Baseline | Neural model |
|---|---|---|---:|---:|
| Abdullah Mueen | [Detection of elevated appliance demand from past readings](F479/README.md) | F1 | 0.689 | 0.716 |
| Antonios Anastasopoulos | [Speech command recognition with fewer labeled training examples](F482/README.md) | F1 | 0.589 | 0.577 |
| David Porfirio | [Gas recognition on later sensor batches](F485/README.md) | F1 | 0.675 | 0.632 |
| Jessica Lin | [Predict low-temperature events on an ordered holdout](F486/README.md) | F1 | 0.944 | 0.918 |
| Shuochao Yao | [Recognition of an upward voice command using spectral frames](F488/README.md) | F1 | 0.514 | 0.698 |
| Kevin Desai | [Standing activity recognition with partially observed inertial features](F493/README.md) | F1 | 0.896 | 0.884 |
| Dhireesha Kudithipudi | [Forest cover classification across wilderness areas](F494/README.md) | F1 | 0.159 | 0.159 |
| Palden Lama | [Image classification with a compute comparison](F495/README.md) | F1 | 0.562 | 0.496 |
| Peyman Najafirad | [House value regression with geographically separated holdouts](F496/README.md) | RMSE | 0.829 | 0.712 |
| Mimi Xie | [Predict recorded heart rate from selected ECG morphology](F501/README.md) | RMSE | 16.099 | 14.837 |
| Latifur Khan | [Classification of an underrepresented gas under batch drift](F504/README.md) | F1 | 0.636 | 0.531 |
| Yapeng Tian | [Bag recognition after removing image regions](F506/README.md) | F1 | 0.869 | 0.898 |
| Tejas Gokhale | [T-shirt recognition with test-only noise](F507/README.md) | F1 | 0.765 | 0.702 |
| Tim Oates | [Stair-ascent classification for unseen participants](F511/README.md) | F1 | 0.942 | 0.939 |
| Ramana Vinjamuri | [Gesture prediction from surface EMG on unseen people](F512/README.md) | F1 | 0.598 | 0.694 |
| Jianwu Wang | [Short-horizon outdoor temperature forecasting](F520/README.md) | RMSE | 0.253 | 0.301 |
| Mohamed Akrout | [Ultrasound recognition under test-only image noise](F521/README.md) | F1 | 0.780 | 0.846 |
| Jian Huang | [Sensor recognition under time-ordered acquisition shift](F522/README.md) | F1 | 0.041 | 0.368 |
| Xiongye Xiao | [Speech recognition with a masked frequency band](F526/README.md) | F1 | 0.640 | 0.780 |
| Christian Skalka | [Forecast outdoor humidity over the next two hours](F638/README.md) | RMSE | 3.571 | 3.546 |

## Running a study

Install the dependencies with `python -m pip install -r requirements.txt`. Place the files identified in the study report and `metrics.json` under the repository's `datasets/` directory, or set `PORTFOLIO_DATA_DIR` to their parent directory. See `data.py` and the active loader for the expected filenames and layout. Use `python train.py LEAD_ID` with the ID from the study's folder name.
