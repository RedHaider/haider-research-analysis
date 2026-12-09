"""Load public benchmarks with cohort, chronology, or official test splits."""
import gzip
import io
import zipfile

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_20newsgroups, fetch_california_housing
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from data import DATA, wearable
from december_data import load_study as previous, temporal_split

REGRESSION = {"energy", "housing", "bike"}
IMAGE = {"fashion", "med"}


def read_csv_member(file, member, **kwargs):
    with zipfile.ZipFile(file) as archive:
        name = next(n for n in archive.namelist() if n.rsplit("/", 1)[-1] == member)
        return pd.read_csv(io.BytesIO(archive.read(name)), **kwargs)


def student(task):
    path = DATA / "student-performance.zip"
    with zipfile.ZipFile(path) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read("student.zip"))) as inner:
            rows = pd.read_csv(io.BytesIO(inner.read("student-mat.csv")), sep=";")
    target = rows.G3.to_numpy()
    if task == "pass":
        target = (target >= 10).astype(int)
    elif task == "absence":
        target = (rows.absences.to_numpy() >= 5).astype(int)
    people = rows.school == "GP"
    train, val = train_test_split(np.flatnonzero(people), test_size=.23, random_state=42)
    test = np.flatnonzero(~people)
    x = pd.get_dummies(rows.drop(columns=["G1","G2","G3","school","absences"]),dtype=float)
    return x.to_numpy(), target, (train,val,test), [path], "https://archive.ics.uci.edu/dataset/320/student+performance"


def bike(task):
    path = DATA / "bike-sharing.zip"
    rows = read_csv_member(path, "hour.csv").sort_values("instant")
    hours = pd.to_datetime(rows.dteday) + pd.to_timedelta(rows.hr, unit="h")
    adjacent = (hours.diff().dt.total_seconds().to_numpy()[1:] == 3600)
    # Lagged weather, and the following hour's known calendar features.
    cols = ["weathersit","temp","atemp","hum","windspeed"]
    calendar = ["season","mnth","hr","holiday","weekday","workingday"]
    x = np.column_stack([rows[cols].to_numpy()[:-1],rows[calendar].to_numpy()[1:]])
    y = rows.cnt.to_numpy()[1:]
    x, y = x[adjacent], y[adjacent]
    split = temporal_split(len(y),24)
    if task == "peak":
        y = (y > np.quantile(y[split[0]],.85)).astype(int)
    return x, y, split, [path], "https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset"


def news(group):
    kwargs = dict(data_home=DATA/"sklearn-cache",remove=("headers","footers","quotes"))
    train = fetch_20newsgroups(subset="train",**kwargs)
    test = fetch_20newsgroups(subset="test",**kwargs)
    def clean(messages, labels, seen):
        texts,y=[],[]
        for item, label in zip(messages,labels):
            item=" ".join(item.lower().split())
            if item and item not in seen:
                seen.add(item)
                texts.append(item)
                y.append(label)
        return texts,y
    seen=set()
    train_x, train_y=clean(train.data,[int(train.target_names[i]==group) for i in train.target],seen)
    test_x, test_y=clean(test.data,[int(test.target_names[i]==group) for i in test.target],seen)
    tr,va=train_test_split(np.arange(len(train_y)),test_size=.23,stratify=train_y,random_state=42)
    y=np.asarray(train_y+test_y)
    vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=4,max_features=1800,sublinear_tf=True)
    vectorizer.fit([train_x[i] for i in tr])
    x=vectorizer.transform(train_x+test_x).astype("float32").toarray()
    return x,y,(tr,va,np.arange(len(train_y),len(y))),[],"https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset"


def med(variant,rng):
    name, label, condition = variant.split(":")
    file=DATA/"medmnist"/(name+".npz")
    x,y=[],[]
    with np.load(file) as data:
        for part, maxrows in (("train",6200),("val",1500),("test",2200)):
            images=data[f"{part}_images"]
            labels=data[f"{part}_labels"].ravel()
            idx=rng.choice(len(labels),min(len(labels),maxrows),replace=False)
            views=images[idx].astype("float32")/255
            if views.ndim==4:
                views=views.mean(axis=-1)
            x.append(views)
            y.append((labels[idx]>=int(label) if name=="retinamnist" else labels[idx]==int(label)).astype(int))
    ends=np.cumsum([0]+[len(a) for a in y])
    split=tuple(np.arange(a,b) for a,b in zip(ends[:-1],ends[1:]))
    if condition=="mask":
        x[-1][:,9:19,9:19]=0
    elif condition=="noise":
        x[-1]=np.clip(x[-1]+rng.normal(0,.13,x[-1].shape),0,1)
    elif condition=="blur":
        x=[a.reshape(-1,14,2,14,2).mean(axis=(2,4)) for a in x]
    return np.concatenate(x),np.concatenate(y),split,[file],"https://medmnist.com/"


def study_setting(study, rng):
    """Apply a distinct research constraint to previously used datasets."""
    mode = study["setting"]
    if mode == "different_wilderness":
        path = DATA / "covertype.zip"
        with zipfile.ZipFile(path) as archive:
            with gzip.GzipFile(fileobj=io.BytesIO(archive.read("covtype.data.gz"))) as file:
                table = pd.read_csv(file, header=None).to_numpy()
        region = table[:, 10:14].argmax(axis=1)
        masks = (np.isin(region, [0, 3]), region == 2, region == 1)
        split = tuple(rng.choice(np.flatnonzero(m), n, replace=False) for m,n in zip(masks,(9500,2700,3200)))
        return np.delete(table[:, :-1], slice(10,14), axis=1), (table[:, -1]==1).astype(int), split, [path], "https://archive.ics.uci.edu/dataset/31/covertype"

    x, y, split, files, url = previous(study)
    tr, va, te = split
    if mode == "sparse_gas":
        minority = tr[y[tr] == 1]
        tr = np.sort(np.r_[tr[y[tr] == 0],rng.choice(minority,120,replace=False)])
    elif mode in ("gas_static", "gas_transient"):
        blocks=x.reshape(len(y),16,8)
        x = blocks[:, :, :2 if mode=="gas_static" else 8]
        if mode=="gas_transient":
            x=x[:,:,2:]
        x=x.reshape(len(y),-1)
    elif mode in ("limb_ecg", "timing_ecg"):
        head = pd.read_csv(DATA/"ptbxl-features.csv", nrows=0)
        cols = head.columns.drop("ecg_id")
        if mode == "limb_ecg":
            cols_kept = [c.endswith(("_I","_II","_III","_aVR","_aVL","_aVF")) for c in cols]
        else:
            cols_kept = ["_PeakTime_" in c or "Duration" in c for c in cols]
        x=x[:,cols_kept]
    else:
        with zipfile.ZipFile(files[0]) as archive:
            names=archive.namelist()
            features=next(n for n in names if n.endswith("/features.txt"))
            text=archive.read(features).decode("utf8").splitlines()
            labels=[]
            for part in ("train","test"):
                member=next(n for n in names if n.endswith(f"/{part}/y_{part}.txt"))
                labels.extend(np.loadtxt(io.BytesIO(archive.read(member)),dtype=int))
        labels=np.asarray(labels)
        if mode=="gyro_only":
            columns=[i for i,v in enumerate(text) if "Gyro" in v]
            x=x[:,columns]
        elif mode=="acc_only":
            columns=[i for i,v in enumerate(text) if "GravityAcc" in v or "BodyAcc" in v]
            x=x[:,columns]
        else:
            keep=np.isin(labels,[4,5,6] if mode=="static_only" else [1,2,3])
            tr,va,te=(part[keep[part]] for part in split)
    return x,y,(tr,va,te),files,url


def is_regression(study):
    return study["dataset"] in REGRESSION and study["variant"]!="peak" or study["dataset"]=="student" and study["variant"]=="grade"


def load_study(study):
    name,variant=study["dataset"],study["variant"]
    rng=np.random.default_rng(1510+int(study["id"][1:]))
    if "setting" in study:
        return study_setting(study,rng)
    if name=="news":
        return news(variant)
    if name=="med":
        return med(variant,rng)
    if name=="student":
        return student(variant)
    if name=="bike":
        return bike(variant)
    if name=="har_sparse":
        x,y,(tr,va,te),files,url=wearable(variant,rng)
        tr=rng.permutation(np.r_[rng.choice(tr[y[tr]==0],350,replace=False),rng.choice(tr[y[tr]==1],70,replace=False)])
        return x,y,(tr,va,te),files,url
    if name=="housing":
        ds=fetch_california_housing(data_home=DATA/"sklearn-cache")
        lat=ds.data[:,6]
        choices=(lat>=37.5,(lat>36)&(lat<37.5),lat<=36)
        return ds.data,ds.target,tuple(np.flatnonzero(a) for a in choices),[],"https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset"
    return previous(study)
