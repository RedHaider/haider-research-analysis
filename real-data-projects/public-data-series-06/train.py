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
torch.set_num_threads(2)
(id, mode) = sys.argv[1:3]
if mode != 'real':
    raise SystemExit('Use real to run the retained public-data experiment.')
ix = ['F692', 'F704', 'F687', 'F702', 'F698', 'F675', 'F690', 'F696', 'F695', 'F701'].index(id)
rng = np.random.default_rng(734 + ix)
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

    def read(group, kind, offset):
        p = data / 'fashion-mnist' / f'{group}-{kind}.gz'
        files.append(p)
        with gzip.open(p, 'rb') as f:
            return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)
    blocks = []
    labels = []
    for (group, n) in [('train', 7000), ('t10k', 2200)]:
        imgs = read(group, 'images-idx3-ubyte', 16).reshape(-1, 28, 28)
        yy = read(group, 'labels-idx1-ubyte', 8)
        rows = rng.choice(len(yy), n, replace=False)
        blocks.append(imgs[rows] / 255)
        labels.append(yy[rows])
    x = np.concatenate(blocks)
    y = np.concatenate(labels)
    if ix == 2:
        y = np.isin(y, [5, 7, 9]).astype(int)
    elif ix == 4:
        y = np.isin(y, [1, 3, 4]).astype(int)
    else:
        y = (y == 8).astype(int)
    split = (np.arange(7000), np.arange(7000, 9200))
    source = 'https://github.com/zalandoresearch/fashion-mnist'
    notes.append('Seeded subset of official train and test partitions. Fashion labels are proxy labels.')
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
        x = [' '.join(t.split()[::2]) for t in x]
        keep = ~pd.Series(x).duplicated().to_numpy()
        x = [t for (t, k) in zip(x, keep) if k]
        y = y[keep]
        notes.append('Retain alternate tokens as a controlled deletion intervention and deduplicate again')
    if ix == 3:
        order = np.argsort([len(t.split()) for t in x], kind='stable')
        c = int(0.75 * len(x))
        split = (order[:c], order[c:])
        notes.append('Length-shift split: train on shorter texts and test on longer texts')
    source = 'https://archive.ics.uci.edu/dataset/228/sms+spam+collection'
    notes.append('Exact-message deduplication, spam as positive class. This is a text classification proxy.')
elif ix in (1, 7):
    (x, y, split) = har()
    y = (y == (6 if ix == 1 else 5)).astype(int)
    source = 'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones'
    notes.append('Published participant-disjoint split. Positive activity is ' + ('laying' if ix == 1 else 'standing'))
    missing = rng.random(x.shape) < (0.24 if ix == 1 else 0.12)
    x[missing] = np.nan
    notes.append('Simulated feature dropouts, replaced by train means and explicit indicators')
elif ix == 5:
    g = load_digits().images / 16
    source = 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html'
    y = g[:, 4, 4].copy()
    x = np.delete(g.reshape(len(g), 64), 36, axis=1)
    notes.append('Fixed withheld center pixel, one image per split unit. Real images are a spatial interpolation proxy.')
elif ix == 6:
    p = data / 'appliances-energy.csv'
    files.append(p)
    table = pd.read_csv(p, parse_dates=['date']).sort_values('date')
    series = table.Appliances.to_numpy(dtype=float)
    source = 'https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction'
    windows = np.lib.stride_tricks.sliding_window_view(series, 30)
    x = windows[:, :24].copy()
    y = windows[:, 24:].mean(axis=1)
    cut = int(0.75 * len(y))
    split = (np.arange(cut - 30), np.arange(cut, len(y)))
    notes.append('Predict the mean of the next six observations from 24 previous readings. Chronological split with a 30-window gap.')
elif ix == 8:
    p = data / 'uci-468-shoppers' / 'online_shoppers_intention.csv'
    files.append(p)
    df = pd.read_csv(p).drop(columns=['PageValues']).drop_duplicates()
    y = df.pop('Revenue').astype(int).to_numpy()
    x = pd.get_dummies(df, columns=['Month', 'OperatingSystems', 'Browser', 'Region', 'TrafficType', 'VisitorType', 'Weekend'], dtype=float).to_numpy()
    source = 'https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset'
    notes.append('Session purchase outcome is a negotiation proxy. Drop PageValues and exact duplicates. One-hot vocabulary built without labels on observed categories before splitting.')
else:
    ds = load_breast_cancer()
    x = ds.data
    y = (ds.target == 0).astype(int)
    source = 'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html'
    notes.append('Wisconsin diagnostic cell-nucleus measurements, malignancy as the positive class.')
if split is None:
    split = train_test_split(np.arange(len(y)), test_size=0.25, random_state=42, stratify=None if reg else y)
(tr, te) = split
if ix == 5:
    x = x.copy()
    x[te] += rng.normal(0, 0.12, x[te].shape)
    notes.append('Independent Gaussian noise added only to observed test pixels (sigma 0.12); target retains original scale')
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
        epochs = 5 if image else 15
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
        coords = np.delete(np.indices((8, 8)).reshape(2, -1).T, 36, axis=0)
        weights = 1 / np.sum((coords - 4) ** 2, axis=1)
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
    if heavy and ix == 4:
        with torch.no_grad():
            for param in net.parameters():
                if param.ndim < 2:
                    continue
                step = param.abs().max().clamp_min(1e-09) / 7
                param.copy_((param / step).round().clamp(-7, 7) * step)
        quantized = scores(y[te], score_result(fn, x[te]))
    return dict(weight_quantization_4bit_test=quantized, test=scores(y[te], test), train=scores(y[tr], train), parameters=params, architecture=arch, hyperparameters=hp, training_seconds=elapsed, cpu_seconds=cpu, batch_inference_seconds=timing, rss_mib=mem.rss / 2 ** 20, cumulative_process_peak_mib=_peak_rss(mem) / 2 ** 20)
with threadpool_limits(2):
    (a, b) = (run(False), run(True))
changes = {k: {'absolute': b['test'][k] - v, 'relative_pct': 100 * (b['test'][k] - v) / abs(v) if v else None} for (k, v) in a['test'].items() if isinstance(v, (float, int))}
count = lambda idx: dict(zip(['negative', 'positive'], np.bincount(y[idx], minlength=2).tolist())) if not reg else None
audit = dict(source=source, notes=notes, rows=len(y), input_columns=x.shape[1], experiment_missing_cells=missing_count, missing_cells_after_preprocessing=int(np.isnan(x).sum()), train_rows=len(tr), validation_rows=len(val) if val is not None else 0, test_rows=len(te), class_counts=count(np.arange(len(y))), train_class_counts=count(tr), test_class_counts=count(te), target_range=[float(np.min(y)), float(np.max(y))], sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
out = dict(dataset=audit, baseline=a, proposed=b, changes=changes, feature_preparation_seconds=prep, environment=dict(torch=torch.__version__, threads=2, device='CPU', cloud_usd=0))
(root / id / (mode + '.json')).write_text(json.dumps(out, indent=2))
print(id, mode, 'done', b['parameters'])
