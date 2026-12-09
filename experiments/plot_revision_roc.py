"""Reproduce the original manuscript ROC style from real held-out scores."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"models"))
from train import FEATURES, FILES, load_data, fit

NAMES={"GHZ":"ROC_ghz","W":"ROC_w","B":"ROC_s"}
COLORS={"rbf":"#EF553B","2":"#00CC96","3":"#AB63FA","4":"#FFA15A","5":"#19D3F3"}
DEGREES=["rbf","2","3","4","5"]

def evaluate(name,kernel,out):
    config=json.loads(Path("configs/selected_model.json").read_text())
    root=Path("fixed_data")/config["selected_variant"]
    model_path=Path(config["model_path"])
    bundle=load(model_path)
    assert bundle["features"]==FEATURES
    tr,va,te=load_data(root,config["seed"])[name]
    saved=pd.read_csv(model_path.parent/"split_indices.csv")
    for partition,d in zip(("train","validation","test"),(tr,va,te)):
        ix=saved.loc[(saved.model==name)&(saved.partition==partition),"row_index"].to_numpy()
        np.testing.assert_array_equal(ix,d.index.to_numpy())
    assert len(tr)==70000 and len(va)==15000 and len(te)==15000
    if kernel=="rbf":
        m=bundle["models"][name]
        params=bundle["parameters"][name]
    else:
        # Fixed comparison protocol from the original notebooks:
        # default C=1, gamma='auto', coef0=1; no tuning on held-out data.
        params=dict(kernel="poly",degree=int(kernel),C=1.,gamma="auto",coef0=1.)
        m=fit(tr,FEATURES,params)
    score=m.decision_function(te[FEATURES])
    auc=float(roc_auc_score(te.label,score))
    accuracy=float(accuracy_score(te.label,m.predict(te[FEATURES])))
    if kernel=="rbf":
        actual=json.loads((model_path.parent/"metrics.json").read_text())["mixed_b"]["test"]["mixed_b"][name]
        np.testing.assert_allclose([auc,accuracy],[actual["roc_auc"],actual["accuracy"]],atol=1e-12,rtol=0)
    fpr,tpr,_=roc_curve(te.label,score)
    out.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(dict(model=name,kernel=kernel,fpr=fpr,tpr=tpr)).to_csv(out/"roc.csv",index=False)
    pd.DataFrame(dict(row_index=te.index,label=te.label.to_numpy(),decision_score=score)).to_csv(out/"scores.csv",index=False)
    (out/"metrics.json").write_text(json.dumps(dict(model=name,kernel=kernel,parameters=params,test_auc=auc,test_accuracy=accuracy,n_train=len(tr),n_test=len(te)),indent=2))
    print(name,kernel,auc,accuracy,flush=True)

def plot(root,out,rbf_only=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.labelsize":14,
        "axes.labelcolor":"#2A3F5F","xtick.color":"#2A3F5F","ytick.color":"#2A3F5F",
        "text.color":"#2A3F5F","axes.edgecolor":"black","axes.linewidth":1.,
        "figure.facecolor":"white","axes.facecolor":"white","legend.frameon":False,
        "pdf.fonttype":42,"savefig.facecolor":"white"})
    reports={}
    curves=[]
    for p in sorted(root.rglob("metrics.json")):
        m=json.loads(p.read_text()); key=(m["model"],m["kernel"])
        assert key not in reports
        reports[key]=m
        c=pd.read_csv(p.parent/"roc.csv",dtype={"kernel":str})
        assert set(c.model)=={key[0]} and set(c.kernel)=={key[1]}
        curves.append(c)
    degrees=["rbf"] if rbf_only else DEGREES
    assert set(reports)=={(n,k) for n in NAMES for k in degrees}
    d=pd.concat(curves,ignore_index=True)
    out.mkdir(parents=True,exist_ok=False)
    for name,file in NAMES.items():
        fig,ax=plt.subplots(figsize=(7.1,6.2))
        ax.plot([0,1],[0,1],color="black",linestyle=(0,(5,5)),lw=1.8,label="Random Guessing")
        for kernel in degrees:
            c=d[(d.model==name)&(d.kernel==kernel)]
            auc=reports[(name,kernel)]["test_auc"]
            label="SVM RBF" if kernel=="rbf" else f"SVM Poly d={kernel}"
            ax.plot(c.fpr,c.tpr,color=COLORS[kernel],lw=1.9,label=f"{label} (AUC = {auc:.4f})")
        ax.set(xlabel="False Positive Rate",ylabel="True Positive Rate",xlim=(0,1),ylim=(-.055,1.055))
        ax.set_xticks(np.linspace(0,1,6)); ax.set_yticks(np.linspace(0,1,6))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g")); ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.legend(loc="lower right",title="Models",fontsize=11,title_fontsize=13,alignment="left",handlelength=2.5)
        ax.tick_params(direction="out",length=5); ax.xaxis.labelpad=12; ax.yaxis.labelpad=12
        fig.tight_layout()
        for ext in ("png","pdf"):
            fig.savefig(out/(file+"."+ext),dpi=300)
        plt.close(fig)
    d.to_csv(out/"roc.csv",index=False)
    pd.DataFrame([dict(**{k:v for k,v in m.items() if k!="parameters"},parameters=json.dumps(m["parameters"])) for m in reports.values()]).to_csv(out/"kernel_metrics.csv",index=False)
    (out/"README.md").write_text("ROC curves use the same fixed 70k training and 15k test split as the selected Mixed-B model. RBF is restored, not retrained. Polynomial baselines (degrees 2–5, matching the original figure legends) use C=1, gamma=auto, coef0=1 from the original notebooks; these are fixed baselines, not separately optimized polynomial kernels. AUC is recomputed from actual decision scores. The original article's degrees 2–9 claim must be revised to 2–5 for these figures. Feature reduction still uses its separate 10k run. No data regeneration.\n")
    print(pd.read_csv(out/"kernel_metrics.csv").to_string(index=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["evaluate","plot"])
    p.add_argument("--model",choices=list(NAMES))
    p.add_argument("--kernel",choices=DEGREES)
    p.add_argument("--root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--rbf-only",action="store_true")
    a=p.parse_args()
    if a.stage=="evaluate": evaluate(a.model,a.kernel,a.out)
    else: plot(a.root,a.out,a.rbf_only)
