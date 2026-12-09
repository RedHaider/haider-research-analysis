import sys

def _peak_rss(memory):
    if hasattr(memory, 'peak_wset'):
        return memory.peak_wset
    from resource import RUSAGE_SELF, getrusage
    peak = getrusage(RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == 'darwin' else peak * 1024

import gzip, io, json, os, sys, time, zipfile, hashlib
from pathlib import Path
import os
DATA_DIR = Path(os.environ.get('PORTFOLIO_DATA_DIR', Path(__file__).resolve().parents[2] / 'datasets')).expanduser()
import numpy as np, pandas as pd, psutil
from sklearn.datasets import make_classification, load_digits, load_breast_cancer, load_wine
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn import metrics as m
from threadpoolctl import threadpool_limits
root = Path(__file__).parent
base = root.parents[1]
sys.path.insert(0, str(base / 'tracking/python-torch-cpu'))
sys.path.insert(0, str(base / 'tracking/torch-dependencies'))
import torch
from torch import nn
torch.set_num_threads(1)
(id, mode) = sys.argv[1:3]
if mode != 'real':
    raise SystemExit('Use real to run the retained public-data experiment.')
profiles = {'F553': (3, 0), 'F569': (1, 1), 'F566': (2, 2), 'F577': (8, 3), 'F562': (6, 4), 'F578': (2, 5), 'F576': (8, 6), 'F551': (1, 7), 'F555': (5, 8), 'F575': (8, 9), 'F579': (2, 10), 'F592': (8, 11), 'F583': (6, 12), 'F570': (2, 13), 'F567': (1, 14), 'F580': (6, 15), 'F598': (5, 16), 'F606': (1, 17), 'F603': (6, 18), 'F574': (9, 19)}
(ix, variant) = profiles[id]
rng = np.random.default_rng(1203 + variant)
torch.manual_seed(42)
reg = ix in (5, 6)
image = ix in (2, 4)
split = None
files = []
source = ''
notes = []
data = DATA_DIR

def har():
    p = data / 'uci-har-240.zip'
    files.append(p)
    with zipfile.ZipFile(p) as z:

        def extract(g, n):
            f = next((s for s in z.namelist() if s.endswith('/' + g + '/' + n + '_' + g + '.txt')))
            return np.loadtxt(io.BytesIO(z.read(f)))
        (a, b) = (extract('train', 'X'), extract('test', 'X'))
        assert not set(extract('train', 'subject')) & set(extract('test', 'subject'))
        return (np.vstack([a, b]), np.r_[extract('train', 'y'), extract('test', 'y')], (np.arange(len(a)), np.arange(len(a), len(a) + len(b))))
if image:
    if id == 'F570':
        p = data / 'medmnist' / 'breastmnist.npz'
        files.append(p)
        with np.load(p) as z:
            (a, b) = (z['train_images'], z['test_images'])
            x = np.concatenate([a, b]) / 255
            y = np.r_[z['train_labels'].ravel(), z['test_labels'].ravel()].astype(int)
        split = (np.arange(len(a)), np.arange(len(a), len(x)))
        x = x.copy()
        x[:, 8:15, 10:17] = 0
        source = 'https://medmnist.com/'
        notes.append('Official BreastMNIST split, positive class follows source label 1. Fixed test and train occlusion in the same image region.')
    else:
        ds = load_digits()
        x = ds.images / 16
        target = {'F566': 9, 'F578': 5, 'F579': 1}[id]
        y = (ds.target == target).astype(int)
        source = 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html'
        if id == 'F578':
            x = x.copy()
            x[:, 1:4, 2:6] = 0
        if id == 'F579':
            x = x + rng.normal(0, 0.08, x.shape)
        notes.append(f'One-vs-rest digit target {target}. Digit identity is a shape-recognition proxy when the paper studies a different modality.')
    if ix == 4:
        edge = 8
        x = x.copy()
        x[:, 2:2 + edge, :edge] = 0
        notes.append('Fixed corner occlusion applied to both arms')
    if ix == 4:
        x = np.floor(x * 7 + 0.5) / 7
        notes.append('Fixed low-precision input quantization to eight intensity levels on the real dataset')
    x = x.reshape(len(y), -1)
elif ix in (3, 9):
    p = data / 'uci-sms-228.zip'
    files.append(p)
    with zipfile.ZipFile(p) as z:
        rows = z.read(next((n for n in z.namelist() if n.endswith('SMSSpamCollection')))).decode('utf8').splitlines()
    messages = {}
    for row in rows:
        (label, body) = row.split('\t', 1)
        messages.setdefault(body, label)
    x = list(messages)
    y = np.array([int(messages[t] == 'spam') for t in x])
    if ix == 9:
        x = [' '.join(t.split()[:max(1, len(t.split()) // 2)]) for t in x]
        keep = ~pd.Series(x).duplicated().to_numpy()
        x = [t for (t, k) in zip(x, keep) if k]
        y = y[keep]
        notes.append('Retain the first half of tokens as a controlled truncation and deduplicate again')
    if id == 'F553':
        order = np.argsort([len(t.split()) for t in x], kind='stable')
        c = int(0.75 * len(x))
        split = (order[:c], order[c:])
        notes.append('Length-shift split: train on shorter texts and test on longer texts')
    source = 'https://archive.ics.uci.edu/dataset/228/sms+spam+collection'
    notes.append('Exact-message deduplication, spam as positive class. This is a text classification proxy.')
elif ix in (1, 7):
    (x, y, split) = har()
    target = {'F569': 2, 'F551': 5, 'F567': 3, 'F606': 4}[id]
    y = (y == target).astype(int)
    source = 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones'
    notes.append('Published participant-disjoint split. Positive activity is ' + str(target))
    missing = rng.random(x.shape) < 0.06 + variant * 0.009
    x[missing] = np.nan
    notes.append('Simulated feature dropouts, replaced by train means and explicit indicators')
elif ix == 5:
    g = load_digits().images / 16
    source = 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html'
    (row, col) = (3, 4) if id == 'F555' else (4, 3)
    y = g[:, row, col].copy()
    x = np.delete(g.reshape(len(g), 64), row * 8 + col, axis=1)
    notes.append('Fixed withheld center pixel, one image per split unit. Real images are a spatial interpolation proxy.')
elif ix == 6:
    p = data / 'appliances-energy.csv'
    files.append(p)
    table = pd.read_csv(p, parse_dates=['date']).sort_values('date')
    column = {'F562': 'T_out', 'F583': 'T6', 'F580': 'T2', 'F603': 'RH_6'}[id]
    series = table[column].to_numpy(dtype=float)
    notes.append('Source series: ' + column)
    source = 'https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction'
    horizon = {'F562': 18, 'F583': 9, 'F580': 4, 'F603': 12}[id]
    windows = np.lib.stride_tricks.sliding_window_view(series, 24 + horizon)
    x = windows[:, :24].copy()
    y = windows[:, 24:].mean(axis=1)
    cut = int(0.75 * len(y))
    split = (np.arange(cut - (24 + horizon)), np.arange(cut, len(y)))
    notes.append(f'Forecast horizon: {horizon} observations')
    notes.append('Predict the mean of the next selected horizon observations from 24 previous readings. Chronological split with a 30-window gap.')
elif id == 'F592':
    import ast
    pf = data / 'ptbxl-features.csv'
    pr = data / 'ptbxl-records.csv'
    files.extend([pf, pr])
    f = pd.read_csv(pf)
    r = pd.read_csv(pr)
    assert 'ecg_id' in f
    df = r[['ecg_id', 'patient_id', 'strat_fold', 'scp_codes']].merge(f, on='ecg_id', validate='one_to_one')
    cols = [c for c in f.columns if c != 'ecg_id' and pd.api.types.is_numeric_dtype(f[c])]
    y = np.array([int('NORM' in ast.literal_eval(t)) for t in df.scp_codes])
    x = df[cols].to_numpy(dtype=float)
    x[~np.isfinite(x)] = np.nan
    tr = np.flatnonzero(df.strat_fold <= 8)
    te = np.flatnonzero(df.strat_fold == 10)
    assert not set(df.patient_id.iloc[tr]) & set(df.patient_id.iloc[te])
    split = (tr, te)
    source = 'https://physionet.org/content/ptb-xl/1.0.3/'
    notes.append('Patient-disjoint PTB-XL folds. Positive indicates NORM code. Fold 9 reserved. Targets concern normal-code recognition and carry no ADHD inference.')
elif id == 'F576':
    from sklearn.datasets import load_svmlight_file
    p = data / 'gas-sensor-drift.zip'
    files.append(p)
    with zipfile.ZipFile(p) as z:
        batches = [load_svmlight_file(io.BytesIO(z.read(f'Dataset/batch{i}.dat')), n_features=128) for i in range(1, 11)]
    x = np.vstack([a.toarray() for (a, _) in batches])
    y = (np.concatenate([b for (_, b) in batches]) == 4).astype(int)
    cut = sum((len(b) for (_, b) in batches[:8]))
    split = (np.arange(cut), np.arange(cut, len(y)))
    source = 'https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset'
    notes.append('Train batches 1 to 8 and test batches 9 to 10. Class 4 versus other gases.')
else:
    p = data / 'uci-468-shoppers' / 'online_shoppers_intention.csv'
    files.append(p)
    df = pd.read_csv(p).drop(columns=['PageValues']).drop_duplicates()
    y = df.pop('Revenue').astype(int).to_numpy()
    cats = ['Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend']
    if id == 'F577':
        is_holdout = df.VisitorType.eq('Returning_Visitor').to_numpy()
    else:
        is_holdout = df.Month.isin(['May', 'June']).to_numpy()
    split = (np.flatnonzero(~is_holdout), np.flatnonzero(is_holdout))
    fit = pd.get_dummies(df.iloc[split[0]], columns=cats, dtype=float)
    test = pd.get_dummies(df.iloc[split[1]], columns=cats, dtype=float).reindex(columns=fit.columns, fill_value=0)
    x = np.zeros((len(df), fit.shape[1]))
    x[split[0]] = fit
    x[split[1]] = test
    source = 'https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset'
    notes.append('Purchase is a public proxy label. Removed PageValues and duplicates; train-only one-hot vocabulary. Holdout: ' + ('returning visitor sessions' if id == 'F577' else 'May and June sessions'))
if split is None:
    split = train_test_split(np.arange(len(y)), test_size=0.25, random_state=42, stratify=None if reg else y)
(tr, te) = split
if ix == 5:
    x = x.copy()
    sigma = 0.1 if id == 'F555' else 0.23
    x[te] += rng.normal(0, sigma, x[te].shape)
    notes.append('Independent Gaussian noise added only to observed test pixels (sigma in code); target retains original scale')
val = None
if ix == 0:
    notes.append('Residual model uses mean and upper-quartile batch log loss')
prep = time.perf_counter()
if ix in (3, 9):
    vec = TfidfVectorizer(max_features=1024, ngram_range=(1, 2), min_df=2)
    x = vec.fit([x[i] for i in tr]).transform(x).toarray()
    missing_count = 0
else:
    missing_count = int(np.isnan(x).sum())
input_missing = np.isnan(x)
mu = np.nan_to_num(np.nanmean(x[tr], axis=0))
x = np.where(input_missing, mu, x)
if ix in (1, 7):
    x = np.c_[x, input_missing.astype(float)]
if not image and ix not in (3, 5, 9):
    x = StandardScaler().fit(x[tr]).transform(x)
x = x.astype('float32')
prep = time.perf_counter() - prep

class Residual(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Dropout(0.12), nn.Linear(width, width))

    def forward(self, x):
        return x + self.net(x)

def build():
    if image:
        side = int(np.sqrt(x.shape[1]))
        return nn.Sequential(nn.Unflatten(1, (1, side, side)), nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.Conv2d(32, 48, 3, padding=1), nn.GELU(), nn.MaxPool2d(2), nn.Conv2d(48, 64, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d(3), nn.Flatten(), nn.Linear(576, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 1))
    return nn.Sequential(nn.Linear(x.shape[1], 192), nn.GELU(), *(Residual(192) for _ in range(4)), nn.LayerNorm(192), nn.Linear(192, 1))

def score_result(fn, a):
    p = fn(a)
    return np.asarray(p).reshape(-1)

def scores(y, p):
    if reg:
        return dict(mae=m.mean_absolute_error(y, p), rmse=float(np.sqrt(m.mean_squared_error(y, p))), r2=m.r2_score(y, p))
    pred = p >= 0.5
    safe = np.clip(np.asarray(p, dtype=float), 1e-07, 1 - 1e-07)
    losses = np.where(y == 1, -np.log(safe), -np.log1p(-safe))
    worst = float(np.mean(np.sort(losses)[-max(1, len(y) // 4):]))
    return dict(upper_quartile_log_loss=worst, accuracy=m.accuracy_score(y, pred), precision=m.precision_score(y, pred, zero_division=0), recall=m.recall_score(y, pred, zero_division=0), f1=m.f1_score(y, pred, zero_division=0), roc_auc=m.roc_auc_score(y, p), average_precision=m.average_precision_score(y, p), brier=m.brier_score_loss(y, p), confusion_matrix=m.confusion_matrix(y, pred, labels=[0, 1]).tolist())

def run(heavy):
    proc = psutil.Process()
    start = time.perf_counter()
    cpu = time.process_time()
    if heavy:
        net = build()
        tx = torch.from_numpy(x)
        center = float(y[tr].mean()) if reg else 0
        scale = max(float(y[tr].std()), 1e-06) if reg else 1
        ty = torch.tensor((y - center) / scale, dtype=torch.float32)
        opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
        loss = nn.MSELoss() if reg else nn.BCEWithLogitsLoss()
        epochs = 5 if image else 10
        net.train()
        for _ in range(epochs):
            for idx in np.array_split(rng.permutation(tr), max(1, int(np.ceil(len(tr) / 128)))):
                opt.zero_grad()
                raw = net(tx[idx]).flatten()
                if ix == 0:
                    per_row = nn.functional.binary_cross_entropy_with_logits(raw, ty[idx], reduction='none')
                    value = 0.5 * (per_row.mean() + per_row.topk(max(1, len(idx) // 4)).values.mean())
                else:
                    value = loss(raw, ty[idx])
                value.backward()
                opt.step()
        net.eval()

        @torch.inference_mode()
        def fn(a):
            raw = torch.cat([net(part).flatten() for part in torch.from_numpy(a).split(128)])
            return (raw * scale + center if reg else raw.sigmoid()).numpy()
        params = sum((p.numel() for p in net.parameters()))
        arch = str(net)
        hp = dict(epochs=epochs, batch_size_cap=128, optimizer='AdamW', learning_rate=0.001, weight_decay=0.01)
        if ix == 0:
            hp['loss'] = 'equal mixture of mean BCE and worst 25% batch BCE'
    elif ix == 5:
        coords = np.delete(np.indices((8, 8)).reshape(2, -1).T, row * 8 + col, axis=0)
        weights = 1 / np.sum((coords - np.array([row, col])) ** 2, axis=1)
        weights = weights / weights.sum()
        fn = lambda a: a @ weights
        params = 0
        arch = 'Fixed inverse-distance interpolation'
        hp = {'distance_power': 2}
    else:
        model = Ridge(alpha=1) if reg else LogisticRegression(max_iter=500, C=1)
        model.fit(x[tr], y[tr])
        fn = model.predict if reg else lambda a: model.predict_proba(a)[:, 1]
        params = int(model.coef_.size + np.asarray(model.intercept_).size)
        arch = str(model)
        hp = dict(model.get_params())
    elapsed = time.perf_counter() - start
    cpu = time.process_time() - cpu
    mem = proc.memory_info()
    t = time.perf_counter()
    for _ in range(5):
        test = score_result(fn, x[te])
    timing = (time.perf_counter() - t) / 5
    train = score_result(fn, x[tr])
    quantized = None
    if heavy and id == 'F576':
        with torch.no_grad():
            for param in net.parameters():
                if param.ndim < 2:
                    continue
                step = param.abs().max().clamp_min(1e-09) / 7
                param.copy_((param / step).round().clamp(-7, 7) * step)
        quantized = scores(y[te], score_result(fn, x[te]))
    return dict(weight_quantization_4bit_test=quantized, test=scores(y[te], test), train=scores(y[tr], train), parameters=params, architecture=arch, hyperparameters=hp, training_seconds=elapsed, cpu_seconds=cpu, batch_inference_seconds=timing, rss_mib=mem.rss / 2 ** 20, cumulative_process_peak_mib=_peak_rss(mem) / 2 ** 20)
with threadpool_limits(1):
    (a, b) = (run(False), run(True))
changes = {k: {'absolute': b['test'][k] - v, 'relative_pct': 100 * (b['test'][k] - v) / abs(v) if v else None} for (k, v) in a['test'].items() if isinstance(v, (float, int))}
count = lambda idx: dict(zip(['negative', 'positive'], np.bincount(y[idx], minlength=2).tolist())) if not reg else None
audit = dict(source=source, notes=notes, rows=len(y), input_columns=x.shape[1], experiment_missing_cells=missing_count, missing_cells_after_preprocessing=int(np.isnan(x).sum()), train_rows=len(tr), validation_rows=len(val) if val is not None else 0, test_rows=len(te), class_counts=count(np.arange(len(y))), train_class_counts=count(tr), test_class_counts=count(te), target_range=[float(np.min(y)), float(np.max(y))], sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
out = dict(dataset=audit, baseline=a, proposed=b, changes=changes, feature_preparation_seconds=prep, environment=dict(torch=torch.__version__, threads=1, device='CPU', cloud_usd=0))
(root / id / (mode + '.json')).write_text(json.dumps(out, indent=2))
print(id, mode, 'done', b['parameters'])
