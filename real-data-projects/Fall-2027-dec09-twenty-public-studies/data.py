"""Dataset loaders and experimental splits for the public-data studies."""

import ast
import gzip
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits, load_svmlight_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

import os

DATA = Path(os.environ.get("PORTFOLIO_DATA_DIR", Path(__file__).resolve().parents[2] / "datasets")).expanduser()



def random_split(labels):
    ids = np.arange(len(labels))
    fit, test = train_test_split(ids, test_size=0.25, stratify=labels, random_state=42)
    train, val = train_test_split(
        fit, test_size=0.2, stratify=labels[fit], random_state=43
    )
    return train, val, test


def sms(variant):
    path = DATA / "uci-sms-228.zip"
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith("SMSSpamCollection"))
        lines = archive.read(name).decode("utf8").splitlines()
    seen = {}
    alphabet = str.maketrans(
        {
            **dict.fromkeys("abcdefghijklmnopqrstuvwxyz", "a"),
            **dict.fromkeys("0123456789", "0"),
        }
    )
    for line in lines:
        label, message = line.split("\t", 1)
        tokens = message.lower().split()
        if not tokens:
            continue
        if variant == "drops":
            tokens = [t for i, t in enumerate(tokens) if i % 3 != 2]
        elif variant == "prefix":
            tokens = tokens[:8]
        elif variant == "suffix":
            tokens = tokens[len(tokens) // 2 :]
        elif variant == "short":
            tokens = tokens[:4]
        elif variant == "order":
            tokens = tokens[1::2] + tokens[::2]
        elif variant == "shape":
            tokens = [t.translate(alphabet) for t in tokens]
        key = " ".join(tokens)
        seen.setdefault(key, set()).add(int(label == "spam"))
    messages = [k for k, v in seen.items() if len(v) == 1]
    y = np.array([next(iter(seen[k])) for k in messages])
    if variant == "length":
        order = np.argsort([len(t.split()) for t in messages], kind="stable")
        n = len(order)
        split = (
            order[: int(0.6 * n)],
            order[int(0.6 * n) : int(0.75 * n)],
            order[int(0.75 * n) :],
        )
    else:
        split = random_split(y)
    vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=3,
        max_features=1536,
        sublinear_tf=True,
    )
    vec.fit([messages[i] for i in split[0]])
    return (
        vec.transform(messages).toarray(),
        y,
        split,
        [path],
        "https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
    )


def wearable(variant, rng):
    path = DATA / "uci-har-240.zip"
    with zipfile.ZipFile(path) as archive:

        def get(group, field):
            name = next(
                n
                for n in archive.namelist()
                if n.endswith(f"/{group}/{field}_{group}.txt")
            )
            return np.loadtxt(io.BytesIO(archive.read(name)))

        a, b = get("train", "X"), get("test", "X")
        people = get("train", "subject")
        test_people = get("test", "subject")
        assert not set(people) & set(test_people)
        y = (np.r_[get("train", "y"), get("test", "y")] == variant).astype(int)
    val_people = rng.choice(np.unique(people), 5, replace=False)
    is_val = np.isin(people, val_people)
    x = np.vstack([a, b])
    if variant == 2:
        starts = rng.integers(0, x.shape[1] - 65, len(x))
        mask = (np.arange(x.shape[1])[None, :] >= starts[:, None]) & (
            np.arange(x.shape[1])[None, :] < starts[:, None] + 64
        )
    else:
        mask = rng.random(x.shape) < 0.08
    x[mask] = np.nan
    return (
        x,
        y,
        (np.flatnonzero(~is_val), np.flatnonzero(is_val), np.arange(len(a), len(x))),
        [path],
        "https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones",
    )


def shop(variant):
    path = DATA / "uci-468-shoppers" / "online_shoppers_intention.csv"
    df = pd.read_csv(path).drop(columns="PageValues").drop_duplicates()
    y = df.pop("Revenue").astype(int).to_numpy()
    if variant == "month":
        early = df.Month.isin(["Feb", "Mar", "May", "June", "Jul", "Aug"]).to_numpy()
        val = df.Month.isin(["Sep", "Oct"]).to_numpy()
        test = df.Month.isin(["Nov", "Dec"]).to_numpy()
        split = tuple(np.flatnonzero(g) for g in (early, val, test))
        df = df.drop(columns="Month")
    else:
        test = df.VisitorType.eq("Returning_Visitor").to_numpy()
        train, val = train_test_split(
            np.flatnonzero(~test), test_size=0.22, stratify=y[~test], random_state=43
        )
        split = train, val, np.flatnonzero(test)
        df = df.drop(columns=["Month", "VisitorType"])
    cat = [
        k
        for k in [
            "OperatingSystems",
            "Browser",
            "Region",
            "TrafficType",
            "VisitorType",
            "Weekend",
        ]
        if k in df
    ]
    train = pd.get_dummies(df.iloc[split[0]], columns=cat, dtype=float)
    x = (
        pd.get_dummies(df, columns=cat, dtype=float)
        .reindex(columns=train.columns, fill_value=0)
        .to_numpy()
    )
    return (
        x,
        y,
        split,
        [path],
        "https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset",
    )


def imaging(kind, variant, rng):
    if kind == "breast":
        path = DATA / "medmnist" / "breastmnist.npz"
        with np.load(path) as data:
            groups = ["train", "val", "test"]
            arrays = [data[g + "_images"] for g in groups]
            x = np.concatenate(arrays).astype(float) / 255
            y = np.concatenate([data[g + "_labels"].ravel() for g in groups]).astype(
                int
            )
        ends = np.cumsum([0] + [len(a) for a in arrays])
        split = tuple(np.arange(a, b) for a, b in zip(ends[:-1], ends[1:]))
        if variant == 1:
            x[:, 10:18, 10:18] = 0
        elif variant == 2:
            x[split[2]] = np.clip(
                x[split[2]] + rng.normal(0, 0.13, x[split[2]].shape), 0, 1
            )
        else:
            x = x.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4))
        return x, y, split, [path], "https://medmnist.com/"
    ds = load_digits()
    x = ds.images.copy() / 16
    if kind == "digits":
        x[:, :3, :3] = 0
        y = (ds.target == variant).astype(int)
        split = random_split(y)
    else:
        y = x[:, 3, 4].copy()
        x[:, 3, 4] = 0
        x[:, 4, 3] = 0
        tr, te = train_test_split(np.arange(len(y)), test_size=0.25, random_state=42)
        tr, va = train_test_split(tr, test_size=0.2, random_state=43)
        split = tr, va, te
    return (
        x,
        y,
        split,
        [],
        "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html",
    )


def load_study(study):
    name, k = study["dataset"], study["variant"]
    rng = np.random.default_rng(720 + int(study["id"][1:]))
    if name == "sms":
        return sms(k)
    if name == "har":
        return wearable(k, rng)
    if name == "shop":
        return shop(k)
    if name in ("breast", "pixel", "digits"):
        return imaging(name, k, rng)
    if name == "energy":
        p = DATA / "appliances-energy.csv"
        df = pd.read_csv(p, parse_dates=["date"]).sort_values("date")
        windows = np.lib.stride_tricks.sliding_window_view(df.RH_6.to_numpy(), 24 + k)
        x = windows[:, :24].copy()
        y = windows[:, 24:].mean(1)
        n = len(y)
        i, j = int(n * 0.62), int(n * 0.8)
        return (
            x,
            y,
            (np.arange(i - 30), np.arange(i, j - 30), np.arange(j, n)),
            [p],
            "https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction",
        )
    if name == "gas":
        p = DATA / "gas-sensor-drift.zip"
        with zipfile.ZipFile(p) as z:
            batches = [
                load_svmlight_file(
                    io.BytesIO(z.read(f"Dataset/batch{i}.dat")), n_features=128
                )
                for i in range(1, 11)
            ]
        x = np.vstack([a.toarray() for a, _ in batches])
        y = (np.concatenate([b for _, b in batches]) == k).astype(int)
        i, j = (sum(len(b) for _, b in batches[:n]) for n in [6, 7])
        return (
            x,
            y,
            (np.arange(i), np.arange(i, j), np.arange(j, len(y))),
            [p],
            "https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset",
        )
    p, q = DATA / "ptbxl-features.csv", DATA / "ptbxl-records.csv"
    f = pd.read_csv(p)
    r = pd.read_csv(q)[["ecg_id", "patient_id", "strat_fold", "scp_codes"]]
    df = r.merge(f, on="ecg_id", validate="one_to_one")
    x = df[
        [c for c in f if c != "ecg_id" and pd.api.types.is_numeric_dtype(f[c])]
    ].to_numpy(dtype=float)
    x[~np.isfinite(x)] = np.nan
    y = np.array([int("NORM" in ast.literal_eval(t)) for t in df.scp_codes])
    split = tuple(
        np.flatnonzero(mask)
        for mask in (df.strat_fold <= 8, df.strat_fold == 9, df.strat_fold == 10)
    )
    assert not set(df.patient_id.iloc[split[0]]) & set(df.patient_id.iloc[split[2]])
    return x, y, split, [p, q], "https://physionet.org/content/ptb-xl/1.0.3/"
