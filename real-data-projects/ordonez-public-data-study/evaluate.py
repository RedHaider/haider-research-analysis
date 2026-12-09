import sys

def _peak_rss(memory):
    if hasattr(memory, 'peak_wset'):
        return memory.peak_wset
    from resource import RUSAGE_SELF, getrusage
    peak = getrusage(RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == 'darwin' else peak * 1024

import json, sys, sqlite3, time, platform, hashlib
from pathlib import Path
import numpy as np, pandas as pd, psutil, sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from threadpoolctl import threadpool_limits
mode = sys.argv[1]
if mode != 'real':
    raise SystemExit('Use real to run the retained public-data experiment.')
start = time.perf_counter()
file = Path(sys.argv[2])
d = pd.read_csv(file)
raw = len(d)
d = d.drop(columns=['PageValues']).drop_duplicates().reset_index(drop=True)
d = d.rename(columns={'Revenue': 'target'})
cats = ['Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend']
d = pd.get_dummies(d, columns=cats, dtype=float)
info = dict(raw_rows=raw, removed_duplicates=raw - len(d), sha256=hashlib.sha256(file.read_bytes()).hexdigest(), source='https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset', excluded=['PageValues'])
baseline = list(d.columns.drop('target'))
model = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=15, min_samples_leaf=30, learning_rate=0.06, l2_regularization=1, class_weight='balanced', early_stopping=False, random_state=42)
y = d['target']
x = d.drop(columns='target')
y = d['target'].astype(int)
missing = int(x.isna().sum().sum())
assert missing == 0
prep = time.perf_counter() - start
(tr, te) = train_test_split(np.arange(len(x)), test_size=0.25, random_state=42, stratify=y)
rows = {}
proc = psutil.Process()
with threadpool_limits(limits=1):
    for (name, cols, est) in [('baseline', baseline, make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500, class_weight='balanced', random_state=42))), ('proposed', list(x), model)]:
        train = x.iloc[tr][cols]
        test = x.iloc[te][cols]
        t = time.perf_counter()
        c = time.process_time()
        est.fit(train, y.iloc[tr])
        sec = time.perf_counter() - t
        cpu = time.process_time() - c
        snapshot = proc.memory_info()
        t = time.perf_counter()
        for _ in range(15):
            scores = est.predict_proba(test)[:, 1]
        infer = (time.perf_counter() - t) / 15
        pred = scores >= 0.5
        truth = y.iloc[te]
        rows[name] = dict(accuracy=accuracy_score(truth, pred), precision=precision_score(truth, pred), recall=recall_score(truth, pred), f1=f1_score(truth, pred), roc_auc=roc_auc_score(truth, scores), train_auc=roc_auc_score(y.iloc[tr], est.predict_proba(train)[:, 1]), confusion_matrix=confusion_matrix(truth, pred).tolist(), training_seconds=sec, cpu_seconds=cpu, inference_batch_seconds=infer, post_fit_rss_mib=snapshot.rss / 1048576, process_peak_working_set_mib=_peak_rss(snapshot) / 1048576, model=str(est))
        if mode == 'real':
            for col in ['Weekend_True', 'VisitorType_Returning_Visitor']:
                if col in test:
                    mask = test[col].astype(bool).to_numpy()
                    rows[name][col] = {str(v): {'n': int(sum(mask == v)), 'f1': f1_score(truth[mask == v], pred[mask == v], zero_division=0)} for v in [False, True]}
info.update(rows=len(y), class_counts=y.value_counts().to_dict(), test_counts=y.iloc[te].value_counts().to_dict(), missing_after_preprocessing=missing, features=len(x.columns))
out = dict(dataset=info, feature_preparation_seconds=prep, results=rows, relative_change_pct={k: 100 * (rows['proposed'][k] / rows['baseline'][k] - 1) for k in ['f1', 'roc_auc', 'training_seconds', 'inference_batch_seconds']}, environment=dict(python=platform.python_version(), sklearn=sklearn.__version__, cpu=platform.processor(), threads=1, cloud_charge_usd=0))
Path(__file__).with_name(mode + '-metrics.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out))
