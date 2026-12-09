"""Public datasets and splits for the December batch."""
import gzip
import io
import zlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import stft
from sklearn.datasets import fetch_california_housing

from batch_data import load_study as load_previous
from data import DATA

def temporal_split(n,gap):
    a,b=int(.61*n),int(.80*n)
    return np.arange(a-gap),np.arange(a,b-gap),np.arange(b,n)

def time_series(kind,variant):
    path=DATA/"appliances-energy.csv"
    column,arg=variant.split(":")
    series=pd.read_csv(path,parse_dates=["date"]).sort_values("date")[column].to_numpy(dtype=float)
    horizon=int(arg) if kind=="energy" else 1
    windows=np.lib.stride_tricks.sliding_window_view(series,24+horizon)
    x=windows[:,:24].copy()
    y=windows[:,24:].mean(axis=1)
    split=temporal_split(len(y),24+horizon)
    if kind=="spike":
        if arg=="low":
            y=y-x[:,-6:].mean(axis=1)
        cutoff=np.quantile(y[split[0]], .9 if arg=="high" else .1)
        y=(y>cutoff if arg=="high" else y<cutoff).astype(int)
    return x,y,split,[path],"https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction"

def audio(variant,rng):
    label,condition=variant.split(":")
    path=DATA/"mini-speech-commands.zip"
    with zipfile.ZipFile(path) as archive:
        names=[n for n in archive.namelist() if n.startswith("mini_speech_commands/") and n.endswith(".wav")]
        rng.shuffle(names)
        x, y, fold = [],[],[]
        for name in names[:4400]:
            rate,w=wavfile.read(io.BytesIO(archive.read(name)))
            w=w.astype("float32")/32768
            w=np.pad(w[:rate],(0,max(0,rate-len(w))))
            _,_,spectrogram=stft(w,fs=rate,nperseg=256,noverlap=128)
            grid=np.log1p(500*np.abs(spectrogram[:96,:120]))
            # Pool the time-frequency view into a fixed 16 by 20 grid.
            grid=grid.reshape(16,6,20,6).mean(axis=(1,3))
            if condition=="mask":
                grid[5:8]=0
            x.append(grid)
            y.append(int(name.split("/")[-2]==label))
            person=Path(name).stem.split("_nohash_")[0]
            fold.append(zlib.crc32(person.encode())%10)
    x,y,fold=np.array(x),np.array(y),np.array(fold)
    split=(np.flatnonzero(fold<6),np.flatnonzero((fold>=6)&(fold<8)),np.flatnonzero(fold>=8))
    if condition=="low":
        selected=np.r_[rng.choice(split[0][y[split[0]]==1],45,replace=False),rng.choice(split[0][y[split[0]]==0],450,replace=False)]
        split=(selected,split[1],split[2])
    return x,y,split,[path],"https://www.tensorflow.org/tutorials/audio/simple_audio"

def fashion(variant,rng):
    positive,condition=variant.split(":")
    paths=[]
    xs, ys=[],[]
    for group,count in (("train",6400),("t10k",1800)):
        image=DATA/"fashion-mnist"/f"{group}-images-idx3-ubyte.gz"
        label=DATA/"fashion-mnist"/f"{group}-labels-idx1-ubyte.gz"
        paths.extend([image,label])
        with gzip.open(image,"rb") as f:
            images=np.frombuffer(f.read(),dtype=np.uint8,offset=16).reshape(-1,28,28)
        with gzip.open(label,"rb") as f:
            labels=np.frombuffer(f.read(),dtype=np.uint8,offset=8)
        idx=rng.choice(len(labels),count,replace=False)
        xs.append(images[idx].astype(float)/255)
        ys.append((labels[idx]==int(positive)).astype(int))
    x,y=np.concatenate(xs),np.concatenate(ys)
    split=np.arange(5100),np.arange(5100,6400),np.arange(6400,len(y))
    if condition=="mask":
        x[:,:13,:13]=0
    if condition=="noise":
        x[split[2]]=np.clip(x[split[2]]+rng.normal(0,.18,x[split[2]].shape),0,1)
    return x,y,split,paths,"https://github.com/zalandoresearch/fashion-mnist"

def emg(label):
    path=DATA/"emg-gestures.zip"
    windows, labels, people = [],[],[]
    with zipfile.ZipFile(path) as archive:
        files=[name for name in archive.namelist() if name.endswith(".txt") and "_raw_data_" in name]
        for name in files:
            person=int(name.split("/")[-2])
            part=pd.read_csv(io.BytesIO(archive.read(name)),sep="\t")
            amp=part[[f"channel{i}" for i in range(1,9)]].to_numpy(dtype=float)
            target=part["class"].to_numpy()
            count=len(target)//64
            w=amp[:count*64].reshape(-1,64,8)
            k=target[:count*64].reshape(-1,64)
            ok=(k==k[:,0,None]).all(axis=1)&(k[:,0]>0)
            windows.extend(w[ok].reshape(-1,8,8,8).std(axis=2).reshape(-1,64))
            labels.extend((k[ok,0]==label).astype(int))
            people.extend([person]*int(ok.sum()))
    x,y,people=np.asarray(windows),np.asarray(labels),np.asarray(people)
    split=np.flatnonzero(people<=22),np.flatnonzero((people>=23)&(people<=28)),np.flatnonzero(people>=29)
    return x,y,split,[path],"https://archive.ics.uci.edu/dataset/481/emg+data+for+gestures"

def ecg_rate():
    features,records=DATA/"ptbxl-features.csv", DATA/"ptbxl-records.csv"
    f=pd.read_csv(features)
    r=pd.read_csv(records)[["ecg_id","patient_id","strat_fold"]]
    joined=r.merge(f,on="ecg_id",validate="one_to_one")
    cols=[c for c in f if "_Area_" in c and not c.endswith("_Global")]
    y=joined.HR__Global.to_numpy(dtype=float)
    valid=np.isfinite(y)&(y>=25)&(y<=240)
    x=joined[cols].to_numpy(dtype=float)
    x[~np.isfinite(x)]=np.nan
    fold=joined.strat_fold.to_numpy()
    split=tuple(np.flatnonzero(valid&sel) for sel in (fold<=8,fold==9,fold==10))
    people=[set(joined.patient_id.iloc[ids]) for ids in split]
    assert all(not a & b for i,a in enumerate(people) for b in people[i+1:])
    return x,y,split,[features,records],"https://physionet.org/content/ptb-xl-plus/1.0.1/"

def load_study(study):
    name,variant=study["dataset"],study["variant"]
    rng=np.random.default_rng(930+int(study["id"][1:]))
    if name in ("energy","spike"):
        return time_series(name,variant)
    if name=="audio":
        return audio(variant,rng)
    if name=="fashion":
        return fashion(variant,rng)
    if name=="ecg_hr":
        return ecg_rate()
    if name=="emg":
        return emg(variant)
    if name=="housing":
        ds=fetch_california_housing(data_home=DATA/"sklearn-cache")
        x,y=ds.data,ds.target
        lat=x[:,6]
        split=np.flatnonzero(lat<36.7),np.flatnonzero((lat>=36.7)&(lat<37.7)),np.flatnonzero(lat>=37.7)
        return x,y,split,[],"https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset"
    if name=="forest":
        path=DATA/"covertype.zip"
        with zipfile.ZipFile(path) as z,gzip.GzipFile(fileobj=io.BytesIO(z.read("covtype.data.gz"))) as f:
            table=pd.read_csv(f,header=None).to_numpy()
        region=table[:,10:14].argmax(1)
        mask=[region<2,region==2,region==3]
        split=tuple(rng.choice(np.flatnonzero(m),min(maxrows,int(m.sum())),replace=False) for m,maxrows in zip(mask,(9500,2700,3200)))
        x=np.delete(table[:,:-1],slice(10,14),axis=1)
        y=(table[:,-1]==variant).astype(int)
        return x,y,split,[path],"https://archive.ics.uci.edu/dataset/31/covertype"
    if name=="breast":
        from data import imaging
        return imaging("breast",variant,rng)
    return load_previous(study)
