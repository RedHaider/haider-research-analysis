"""Validation-tuned tree comparator for the tabular and forecasting studies."""
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil
from sklearn import metrics
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from study_data import is_regression, load_study
from train import peak_rss, choose_threshold, evaluate

root=Path(__file__).resolve().parent
studies=json.loads((root/"studies.json").read_text(encoding="utf-8-sig"))
for study in studies:
    output=root/study["id"]/"tree-baseline.json"
    if output.exists():
        old=json.loads(output.read_text(encoding="utf8"))
        if old.get("study",{}).get("setting")==study.get("setting"):
            continue
    if study["dataset"] not in {"ecg","energy","gas","forest","housing","spike","bike","student"}:
        continue
    x,y,(tr,va,te),_,_=load_study(study)
    reg=is_regression(study)
    started=perf_counter()
    cpu=process_time()
    best=None
    with threadpool_limits(1):
        for leaves in (7,15,31):
            kwargs=dict(max_leaf_nodes=leaves,max_iter=70,learning_rate=.08,l2_regularization=1,random_state=42,early_stopping=False)
            model=HistGradientBoostingRegressor(**kwargs) if reg else HistGradientBoostingClassifier(class_weight="balanced",**kwargs)
            model.fit(x[tr],y[tr])
            def predict(a,selected=model):
                return selected.predict(a) if reg else selected.predict_proba(a)[:,1]
            val=predict(x[va])
            criterion=-metrics.mean_squared_error(y[va],val) if reg else metrics.average_precision_score(y[va],val)
            if best is None or criterion>best[0]:
                best=(criterion,predict,model,val)
        fit=perf_counter()-started
        fit_cpu=process_time()-cpu
        memory=psutil.Process().memory_info()
        _,pred,model,val=best
        threshold=None if reg else choose_threshold(y[va],val)
        started=perf_counter()
        for _ in range(5):
            test=pred(x[te])
        latency=(perf_counter()-started)/5
        result=dict(study=study,test=evaluate(y[te],test,reg,threshold),validation=evaluate(y[va],val,reg,threshold),
            train=evaluate(y[tr],pred(x[tr]),reg,threshold),threshold=threshold,
            hyperparameters=model.get_params(),validation_leaf_grid=[7,15,31],training_seconds=fit,cpu_seconds=fit_cpu,
            batch_inference_seconds=latency,post_fit_rss_mib=memory.rss/2**20,process_peak_mib=peak_rss(memory)/2**20)
    folder=root/study["id"]
    folder.mkdir(exist_ok=True)
    (folder/"tree-baseline.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print(study["id"],"tree baseline saved",flush=True)
