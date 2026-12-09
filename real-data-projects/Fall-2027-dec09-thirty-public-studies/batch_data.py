"""Load the second batch's public data and apply task-specific stress tests."""
import ast
import io
import zipfile
import re

import numpy as np
import pandas as pd
from sklearn.datasets import load_svmlight_file
from sklearn.feature_extraction.text import TfidfVectorizer

from data import DATA, imaging, random_split, shop, wearable


def ecg(code):
    features=DATA/"ptbxl-features.csv"
    records=DATA/"ptbxl-records.csv"
    f=pd.read_csv(features)
    r=pd.read_csv(records)[["ecg_id","patient_id","strat_fold","scp_codes"]]
    df=r.merge(f,on="ecg_id",validate="one_to_one")
    cols=[c for c in f if c!="ecg_id" and pd.api.types.is_numeric_dtype(f[c])]
    x=df[cols].to_numpy(dtype=float)
    x[~np.isfinite(x)]=np.nan
    codes=[ast.literal_eval(t) for t in df.scp_codes]
    alternatives={"STTC":{"NDT","NST_","DIG","LNGQT","ISC_","ISCLA","ISCIL","ISCAL","ISCAS","ISCLI","ISCIN","ANEUR","EL","INJAS","INJAL","INJIN","INJLA","INJIL","STD_","STE_"},"AFIB":{"AFIB"}}
    y=np.array([bool(alternatives[code].intersection(c)) for c in codes],dtype=int)
    splits=tuple(np.flatnonzero(mask) for mask in (df.strat_fold<=8,df.strat_fold==9,df.strat_fold==10))
    groups=[set(df.patient_id.iloc[idx]) for idx in splits]
    assert all(not a & b for i,a in enumerate(groups) for b in groups[i+1:])
    return x,y,splits,[features,records],"https://physionet.org/content/ptb-xl/1.0.3/"


def energy(value):
    col,steps=value.split(":")
    horizon=int(steps)
    path=DATA/"appliances-energy.csv"
    seq=pd.read_csv(path,parse_dates=["date"]).sort_values("date")[col].to_numpy(dtype=float)
    w=np.lib.stride_tricks.sliding_window_view(seq,24+horizon)
    x,y=w[:,:24].copy(),w[:,24:].mean(axis=1)
    i,j=int(len(y)*.62),int(len(y)*.8)
    gap=24+horizon
    split=np.arange(i-gap),np.arange(i,j-gap),np.arange(j,len(y))
    return x,y,split,[path],"https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction"


def text_form(variant):
    p=DATA/"uci-sms-228.zip"
    with zipfile.ZipFile(p) as archive:
        name=next(n for n in archive.namelist() if n.endswith("SMSSpamCollection"))
        raw=archive.read(name).decode("utf-8").splitlines()
    cleaned={}
    for line in raw:
        label,msg=line.split("\t",1)
        msg=msg.lower()
        if variant=="nolex":
            msg=re.sub(r"[a-z]+",lambda m:str(len(m[0])),msg)
        else:
            msg=re.sub(r"[\W_]+"," ",msg)
        normalized=" ".join(msg.split())
        if normalized:
            cleaned.setdefault(normalized,set()).add(int(label=="spam"))
    messages=[k for k,v in cleaned.items() if len(v)==1]
    y=np.array([next(iter(cleaned[k])) for k in messages])
    split=random_split(y)
    vectorizer=TfidfVectorizer(analyzer="char",ngram_range=(2,4),min_df=3,max_features=1536,sublinear_tf=True)
    vectorizer.fit([messages[i] for i in split[0]])
    return vectorizer.transform(messages).toarray(),y,split,[p],"https://archive.ics.uci.edu/dataset/228/sms+spam+collection"


def load_study(study):
    name,variant=study["dataset"],study["variant"]
    rng=np.random.default_rng(int(study["id"][1:])+2026)
    if name=="ecg":
        return ecg(variant)
    if name=="energy":
        return energy(variant)
    if name=="sms":
        return text_form(variant)
    if name=="har":
        x,y,split,files,url=wearable(variant,rng)
        if variant==4:
            starts=rng.integers(0,x.shape[1]-64,len(x))
            positions=np.arange(x.shape[1])
            mask=(positions>=starts[:,None]) & (positions<starts[:,None]+64)
            x[mask]=np.nan
        return x,y,split,files,url
    if name=="shop":
        x,y,split,files,url=shop(variant)
        mask=rng.random((len(y),min(8,x.shape[1])))<.12
        x[:,:mask.shape[1]][mask]=np.nan
        return x,y,split,files,url
    if name=="gas":
        p=DATA/"gas-sensor-drift.zip"
        with zipfile.ZipFile(p) as z:
            batches=[load_svmlight_file(io.BytesIO(z.read(f"Dataset/batch{i}.dat")),n_features=128) for i in range(1,11)]
        x=np.vstack([a.toarray() for a,_ in batches])
        y=(np.concatenate([b for _,b in batches])==variant).astype(int)
        ends=np.cumsum([len(t) for _,t in batches])
        return x,y,(np.arange(ends[5]),np.arange(ends[5],ends[7]),np.arange(ends[7],len(y))),[p],"https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset"
    if name=="breast":
        x,y,splits,files,url=imaging("breast",3 if variant=="lowres" else 0,rng)
        tr,va,te=splits
        if variant=="low-dose":
            x[te]=np.clip(rng.poisson(x[te]*13)/13,0,1)
        elif variant=="imbalance":
            pos=tr[y[tr]==1]
            tr=np.r_[tr[y[tr]==0],rng.choice(pos,max(20,len(pos)//4),replace=False)]
        elif variant=="occlusion":
            x[te,5:13,8:16]=0
            x[te]=np.clip(x[te]+rng.normal(0,.07,x[te].shape),0,1)
        return x,y,(tr,va,te),files,url
    x,y,split,files,url=imaging(name,variant,rng)
    if name=="digits":
        x[:,:,1:-1]=(x[:,:,:-2]+2*x[:,:,1:-1]+x[:,:,2:])/4
    elif variant==0:
        x[:,2:5,3:6]=0
    elif variant==1:
        x[rng.random(x.shape)<.18]=0
    else:
        x=np.clip(x+rng.normal(0,.10,(len(y),1,8)),0,1)
        x[:,3,4]=0
        x[:,4,3]=0
    return x,y,split,files,url
