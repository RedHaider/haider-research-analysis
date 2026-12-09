import sys

def _peak_rss(memory):
    if hasattr(memory, 'peak_wset'):
        return memory.peak_wset
    from resource import RUSAGE_SELF, getrusage
    peak = getrusage(RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == 'darwin' else peak * 1024

import io, json, sys, time, zipfile
from pathlib import Path
import os
DATA_DIR = Path(os.environ.get('PORTFOLIO_DATA_DIR', Path(__file__).resolve().parents[2] / 'datasets')).expanduser()
import numpy as np, psutil, sklearn
from sklearn.datasets import load_digits, load_breast_cancer, load_wine, make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, average_precision_score
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).parent
IDS = ['F617', 'F618', 'F623', 'F625', 'F636', 'F651', 'F670']
INDEX = IDS.index(sys.argv[1])
MODE = sys.argv[2]
if MODE != 'real':
    raise SystemExit('Use real to run the retained public-data experiment.')
rng = np.random.default_rng(42)

def log(c=1, indicator=False):
    return make_pipeline(SimpleImputer(add_indicator=indicator), StandardScaler(), LogisticRegression(C=c, max_iter=1000, class_weight='balanced'))

def har():
    z = zipfile.ZipFile(DATA_DIR / 'uci-har-240.zip')
    inner = next((s for s in z.namelist() if s.lower().endswith('.zip')), None)
    if inner:
        z = zipfile.ZipFile(io.BytesIO(z.read(inner)))

    def data(split, name):
        f = next((s for s in z.namelist() if s.endswith('/' + split + '/' + name + '_' + split + '.txt')))
        return np.loadtxt(io.BytesIO(z.read(f)))
    return [(data(g, 'X'), data(g, 'y').astype(int), data(g, 'subject').astype(int)) for g in ['train', 'test']]
subjects = None
if INDEX in (4, 6):
    ((a, b, c), (d, e, f)) = har()
    x = np.vstack([a, d])
    y = (np.r_[b, e] == 6).astype(int)
    subjects = np.r_[c, f]
    tr = np.arange(len(a))
    te = np.arange(len(a), len(x))
    assert not set(c) & set(f)
    source = 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones'
else:
    ds = [load_digits, load_digits, load_wine, load_breast_cancer, None, load_breast_cancer][INDEX]()
    x = ds.data.copy()
    target = 9 if INDEX in (0, 1) else 0
    y = (ds.target == target).astype(int)
    name = 'digits' if INDEX in (0, 1) else 'wine' if INDEX == 2 else 'breast_cancer'
    source = 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_' + name + '.html'
    (tr, te) = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=42)
original_missing = int(np.isnan(x).sum())
if INDEX == 3:
    mask = rng.random(x.shape) < np.where(y[:, None] == 1, 0.3, 0.1)
    x[mask] = np.nan
extra = x
train = x[tr]
test = x[te]
yt = y[tr]
truth = y[te]

def counts(a):
    return np.bincount(a, minlength=2).tolist()

def estimate(which):
    if INDEX == 0:
        est = IsolationForest(n_estimators=150, random_state=42, n_jobs=1) if which else None
        normal = train[yt == 0]
        mu = normal.mean(0)
        sd = normal.std(0).clip(0.01)
        if est is not None:
            est.fit(normal)
            fn = lambda a: -est.score_samples(a)
        else:
            fn = lambda a: np.mean(((a - mu) / sd) ** 2, axis=1)
        cutoff = np.quantile(fn(normal), 0.95)
        return (fn, cutoff, repr(est) if est is not None else 'Mean squared feature z-score', counts(yt))
    if INDEX == 1:
        rows = few
        xx = train[rows]
        yy = yt[rows]
        if which:
            p = xx[yy == 1]
            synth = rng.normal(p.mean(0), p.std(0), size=(160, x.shape[1]))
            xx = np.vstack([xx, synth])
            yy = np.r_[yy, np.ones(len(synth), dtype=int)]
        est = log()
        est.fit(xx, yy)
        return (lambda a: est.predict_proba(a)[:, 1], 0.5, repr(est), counts(yy))
    if INDEX == 5:
        subsets = [np.arange(len(yt))] if not which else [np.r_[known, rng.choice(unlabelled, len(known) * 3, replace=False)] for _ in range(15)]
        models = [log().fit(train[i], weak[i]) for i in subsets]
        return (lambda a: np.mean([m.predict_proba(a)[:, 1] for m in models], axis=0), 0.5, f'{len(models)} balanced logistic models, C=1', counts(weak))
    if INDEX == 2:
        est = GridSearchCV(log(), {'logisticregression__C': [0.001, 0.01, 0.1, 1, 10, 100]}, cv=StratifiedKFold(4, shuffle=True, random_state=42), scoring='roc_auc', n_jobs=1) if which else log(1)
    elif INDEX == 3:
        est = log(indicator=bool(which))
    elif INDEX == 6 and which:
        est = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=1, class_weight='balanced', random_state=42)
    else:
        est = log()
    est.fit(train, yt)
    return (lambda a: est.predict_proba(a)[:, 1], 0.5, repr(est) + (str(est.best_params_) if hasattr(est, 'best_params_') else ''), counts(yt))
if INDEX == 1:
    few = np.r_[np.where(yt == 0)[0], rng.choice(np.where(yt == 1)[0], 20, replace=False)]
if INDEX == 5:
    known = rng.choice(np.where(yt == 1)[0], max(8, int(sum(yt) * 0.25)), replace=False)
    weak = np.zeros_like(yt)
    weak[known] = 1
    unlabelled = np.where(weak == 0)[0]

def evaluate(which):
    global train, test
    if INDEX in (4, 6):
        features = x if which else x[:, :3]
        (train, test) = (features[tr], features[te])
    proc = psutil.Process()
    t = time.perf_counter()
    cpu = time.process_time()
    (fn, cutoff, architecture, training_labels) = estimate(which)
    seconds = time.perf_counter() - t
    cpu = time.process_time() - cpu
    rss = proc.memory_info()
    t = time.perf_counter()
    for _ in range(7):
        score = fn(test)
    latency = (time.perf_counter() - t) / 7
    pred = score >= cutoff
    slices = {}
    for (label, mask) in [('lower_feature0', test[:, 0] <= np.nanmedian(train[:, 0])), ('higher_feature0', test[:, 0] > np.nanmedian(train[:, 0]))]:
        if mask.any():
            slices[label] = {'n': int(mask.sum()), 'f1': f1_score(truth[mask], pred[mask], zero_division=0)}
    return dict(accuracy=accuracy_score(truth, pred), precision=precision_score(truth, pred, zero_division=0), recall=recall_score(truth, pred, zero_division=0), f1=f1_score(truth, pred, zero_division=0), roc_auc=roc_auc_score(truth, score), average_precision=average_precision_score(truth, score), train_auc=roc_auc_score(yt, fn(train)), confusion_matrix=confusion_matrix(truth, pred, labels=[0, 1]).tolist(), train_seconds=seconds, cpu_seconds=cpu, batch_inference_seconds=latency, post_fit_rss_mib=rss.rss / 2 ** 20, process_peak_mib=_peak_rss(rss) / 2 ** 20, threshold=float(cutoff), architecture=architecture, training_label_counts=training_labels, feature_count=test.shape[1], feature0_slices=slices)
with threadpool_limits(1):
    (baseline, proposed) = (evaluate(0), evaluate(1))
keys = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'average_precision', 'train_seconds', 'batch_inference_seconds']
out = dict(dataset=dict(source=source, rows=len(y), features=x.shape[1], class_counts=counts(y), train_counts=counts(yt), test_counts=counts(truth), original_missing=original_missing, experiment_missing=int(np.isnan(x).sum()), subjects_train=len(set(subjects[tr])) if subjects is not None else None, subjects_test=len(set(subjects[te])) if subjects is not None else None), baseline=baseline, proposed=proposed, relative_change_pct={k: 100 * (proposed[k] / baseline[k] - 1) if baseline[k] else None for k in keys}, absolute_change={k: proposed[k] - baseline[k] for k in keys}, environment={'sklearn': sklearn.__version__, 'threads': 1, 'cloud_charge_usd': 0})
(ROOT / sys.argv[1] / (MODE + '.json')).write_text(json.dumps(out, indent=2))
