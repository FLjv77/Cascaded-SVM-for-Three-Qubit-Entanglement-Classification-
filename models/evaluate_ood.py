"""Evaluate certified binary labels only; never tune on OOD."""
import argparse
import json
from pathlib import Path
import pandas as pd
from joblib import load
from train import cascade_predict
from sklearn.metrics import confusion_matrix
from collections import Counter

def evaluate(model,data,output):
    bundle=load(model)
    features=bundle["features"]
    reports={}
    for family in ("horodecki","edge","upb","x"):
        d=pd.read_csv(Path(data)/(family+".csv"))
        result={}
        predictions=d.copy()
        for name,m in bundle["models"].items():
            f=features[name] if isinstance(features,dict) else features
            predictions["pred_"+name]=m.predict(d[f])
        predictions["pred_cascade"]=cascade_predict(bundle["models"],d,features)
        for name,m in bundle["models"].items():
            f=features[name] if isinstance(features,dict) else features
            y=d["label_"+name]
            # Lower classifiers are only defined on their nested domains.
            keep=y.notna()
            if name=="W": keep &= d.label_GHZ.eq(0)
            if name=="B": keep &= d.label_GHZ.eq(0) & d.label_W.eq(0)
            pred=predictions["pred_"+name]
            result[name]={"n_total":len(d),"n_certified":int(keep.sum()),
                "n_unknown_or_outside_domain":int((~keep).sum()),"n_positive":int((y[keep]==1).sum()),"n_negative":int((y[keep]==0).sum()),
                "accuracy":float((pred[keep]==y[keep]).mean()) if keep.any() else None}
        keep=d.label_GHZ.eq(1) | (d.label_GHZ.eq(0) & (d.label_W.eq(1) | (d.label_W.eq(0) & d.label_B.notna())))
        if keep.any():
            truth=d.loc[keep].apply(lambda x: "GHZ" if x.label_GHZ==1 else "W" if x.label_W==1 else "B" if x.label_B==1 else "S",axis=1)
            pred=cascade_predict(bundle["models"],d.loc[keep],features)
            result["cascade"]={"n_total":len(d),"n_certified":int(keep.sum()),"accuracy":float((pred==truth).mean()),"class_order":["S","B","W","GHZ"],"confusion_matrix":confusion_matrix(truth,pred,labels=["S","B","W","GHZ"]).tolist()}
        else:
            result["cascade"]={"n_total":len(d),"n_certified":0,"accuracy":None}
        result["cascade"]["n_uncertified"]=int((~keep).sum())
        result["cascade"]["all_prediction_counts"]=dict(Counter(predictions.pred_cascade))
        result["cascade"]["uncertified_prediction_counts"]=dict(Counter(predictions.loc[~keep,"pred_cascade"]))
        p=Path(output); p.parent.mkdir(parents=True,exist_ok=True)
        predictions.to_csv(p.parent/(family+"_predictions.csv"),index=False)
        reports[family]=result
    p=Path(output); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(reports,indent=2))
    print(json.dumps(reports,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--data",default="ood_datasets")
    p.add_argument("--output",default="ood_results/metrics.json")
    a=p.parse_args(); evaluate(a.model,a.data,a.output)
