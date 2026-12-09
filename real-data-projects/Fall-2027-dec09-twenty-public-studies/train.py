"""Fit a lightweight baseline and one tuned neural model for a public-data study."""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
import sys

import numpy as np
import psutil
from sklearn import metrics
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
for folder in ("python-torch-cpu", "torch-dependencies"):
    local = ROOT.parents[1] / "tracking" / folder
    if local.exists():
        sys.path.insert(0, str(local))
import torch
from torch import nn
from december_data import load_study


def peak_rss(memory):
    if hasattr(memory, "peak_wset"):
        return memory.peak_wset
    from resource import RUSAGE_SELF, getrusage
    import sys
    peak = getrusage(RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.layers(x)


def model_for(kind, shape):
    if kind in ("breast", "digits", "pixel", "audio", "fashion"):
        return nn.Sequential(
            nn.Unflatten(1, (1, *shape)),
            nn.Conv2d(1, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(3),
            nn.Flatten(),
            nn.Linear(576, 192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, 1),
        )
    if kind in ("energy", "spike"):
        return nn.Sequential(
            nn.Unflatten(1, (1, 24)),
            nn.Conv1d(1, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, 96, 5, padding=2),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(2304, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
    width = 160
    return nn.Sequential(
        nn.Linear(shape[0], width),
        nn.GELU(),
        *(ResidualBlock(width) for _ in range(4)),
        nn.LayerNorm(width),
        nn.Linear(width, 1)
    )


def evaluate(labels, scores, regression, threshold):
    if regression:
        return {
            "mae": metrics.mean_absolute_error(labels, scores),
            "rmse": metrics.root_mean_squared_error(labels, scores),
            "r2": metrics.r2_score(labels, scores),
        }
    p = scores >= threshold
    return {
        "f1": metrics.f1_score(labels, p, zero_division=0),
        "precision": metrics.precision_score(labels, p, zero_division=0),
        "recall": metrics.recall_score(labels, p, zero_division=0),
        "accuracy": metrics.accuracy_score(labels, p),
        "auroc": metrics.roc_auc_score(labels, scores),
        "average_precision": metrics.average_precision_score(labels, scores),
        "brier": metrics.brier_score_loss(labels, scores),
        "confusion": metrics.confusion_matrix(labels, p, labels=[0, 1]).tolist(),
    }


def choose_threshold(labels, scores):
    values = np.linspace(0.05, 0.95, 37)
    return float(
        max(
            values, key=lambda t: metrics.f1_score(labels, scores >= t, zero_division=0)
        )
    )


def dimensions(y, idx, reg):
    return {
        "rows": len(idx),
        "class_counts": None if reg else np.bincount(y[idx], minlength=2).tolist(),
    }


def run(study):
    reg = study["dataset"] in ("energy", "pixel", "housing", "ecg_hr")
    images = study["dataset"] in ("digits", "breast", "pixel", "audio", "fashion")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    prep = time.perf_counter()
    x, y, (tr, va, te), files, url = load_study(study)
    assert not set(tr) & set(va) and not set(tr) & set(te) and not set(va) & set(te)
    shape = x.shape[1:]
    x = x.reshape(len(y), -1)
    missing = int(np.isnan(x).sum())
    fill = np.nan_to_num(np.nanmean(x[tr], axis=0))
    x = np.where(np.isnan(x), fill, x)
    if not images and study["dataset"] != "sms":
        x = StandardScaler().fit(x[tr]).transform(x)
    x = x.astype("float32")
    prep = time.perf_counter() - prep
    proc = psutil.Process()

    def benchmark(fit):
        start = time.perf_counter()
        cpu = time.process_time()
        predict, details = fit()
        wall = time.perf_counter() - start
        elapsed_cpu = time.process_time() - cpu
        mem = proc.memory_info()
        validation = predict(x[va])
        cutoff = None if reg else choose_threshold(y[va], validation)
        start = time.perf_counter()
        for _ in range(5):
            test = predict(x[te])
        duration = (time.perf_counter() - start) / 5
        return dict(
            details,
            threshold=cutoff,
            test=evaluate(y[te], test, reg, cutoff),
            train=evaluate(y[tr], predict(x[tr]), reg, cutoff),
            validation=evaluate(y[va], validation, reg, cutoff),
            training_seconds=wall,
            cpu_seconds=elapsed_cpu,
            batch_inference_seconds=duration,
            post_fit_rss_mib=mem.rss / 2**20,
            process_peak_mib=peak_rss(mem) / 2**20,
        )

    def fit_baseline():
        candidates = [0.1, 1, 10]
        scores = []
        for c in candidates:
            model = (
                Ridge(alpha=c)
                if reg
                else LogisticRegression(C=c, max_iter=550, class_weight="balanced")
            )
            model.fit(x[tr], y[tr])
            f = (
                model.predict
                if reg
                else lambda a, fitted=model: fitted.predict_proba(a)[:, 1]
            )
            value = (
                -metrics.mean_squared_error(y[va], f(x[va]))
                if reg
                else metrics.average_precision_score(y[va], f(x[va]))
            )
            scores.append((value, c, f, model))
        _, c, f, model = max(scores, key=lambda item: item[0])
        return f, {
            "architecture": str(model),
            "regularization_grid": candidates,
            "regularization": c,
            "parameters": int(model.coef_.size + np.asarray(model.intercept_).size),
        }

    def fit_deep():
        net = model_for(study["dataset"], shape)
        inputs = torch.from_numpy(x)
        center = float(y[tr].mean()) if reg else 0.0
        scale = max(float(y[tr].std()), 1e-6) if reg else 1.0
        target = torch.tensor((y - center) / scale, dtype=torch.float32)
        criterion = (
            nn.MSELoss()
            if reg
            else nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor(float(sum(y[tr] == 0) / sum(y[tr] == 1)))
            )
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)

        @torch.inference_mode()
        def predict(a):
            net.eval()
            raw = torch.cat(
                [net(batch).flatten() for batch in torch.from_numpy(a).split(128)]
            )
            return (raw * scale + center if reg else raw.sigmoid()).numpy()

        best = float("-inf")
        best_state = None
        best_epoch = 0
        for epoch in range(1, 13):
            net.train()
            for idx in np.array_split(rng.permutation(tr), int(np.ceil(len(tr) / 128))):
                optimizer.zero_grad()
                loss = criterion(net(inputs[idx]).flatten(), target[idx])
                loss.backward()
                optimizer.step()
            pred = predict(x[va])
            value = (
                -metrics.mean_squared_error(y[va], pred)
                if reg
                else metrics.average_precision_score(y[va], pred)
            )
            if value > best:
                best = value
                best_state = copy.deepcopy(net.state_dict())
                best_epoch = epoch
            elif epoch - best_epoch >= 4:
                break
        net.load_state_dict(best_state)
        return predict, {
            "architecture": str(net),
            "parameters": sum(t.numel() for t in net.parameters()),
            "epochs_run": epoch,
            "best_epoch": best_epoch,
            "batch_size_limit": 128,
            "optimizer": "AdamW",
            "learning_rate": 0.001,
            "weight_decay": 0.01,
        }

    baseline, deep = benchmark(fit_baseline), benchmark(fit_deep)
    delta = {}
    for k, v in baseline["test"].items():
        if isinstance(v, list):
            continue
        diff = deep["test"][k] - v
        delta[k] = {
            "absolute": diff,
            "relative_pct": 100 * diff / abs(v) if v else None,
        }
    audit = {
        "source": url,
        "rows": len(y),
        "features": int(x.shape[1]),
        "missing_cells_before_imputation": missing,
        "missing_after_imputation": int(np.isnan(x).sum()),
        "total": dimensions(y, np.arange(len(y)), reg),
        "partitions": {
            k: dimensions(y, v, reg)
            for k, v in zip(("train", "validation", "test"), (tr, va, te))
        },
        "preprocessing_seconds": prep,
        "file_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        },
    }
    dest = ROOT / study["id"]
    dest.mkdir(exist_ok=True)
    result = {
        "study": study,
        "dataset": audit,
        "baseline": baseline,
        "deep": deep,
        "test_delta": delta,
        "environment": {
            "device": "CPU",
            "threads": 1,
            "torch": torch.__version__,
            "cloud_usd": 0,
        },
    }
    (dest / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
    )
    print(study["id"], "complete", deep["parameters"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lead_id")
    args = parser.parse_args()
    choices = {
        s["id"]: s
        for s in json.loads((ROOT / "studies.json").read_text(encoding="utf-8-sig"))
    }
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(choices[args.lead_id])
