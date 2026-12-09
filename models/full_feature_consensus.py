"""Reproduce the manuscript's feature ranking and consensus on the fixed selected split."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import load,dump
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

TRAIN_LIMIT=70000
VALIDATION_LIMIT=15000

def subset(d,n,seed):
    if len(d)<=n: return d
    a,_=train_test_split(d,train_size=n,stratify=d.label,random_state=seed)
    return a
from train import FILES,FEATURES,CLASSES,load_data,fit,metrics,cascade_set,cascade_predict
from consensus import consensus_order

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2)+"\n")

def inputs():
    c=json.loads(Path("configs/selected_model.json").read_text())
    root=Path("fixed_data")/c["selected_variant"]
    b=load(c["model_path"])
    assert b["features"]==FEATURES and set(b["models"])==set(FILES)
    splits=load_data(root,c["seed"])
    saved=pd.read_csv(Path(c["model_path"]).parent/"split_indices.csv")
    for name,parts in splits.items():
        for part,d in zip(("train","validation","test"),parts):
            ix=saved.loc[(saved.model==name)&(saved.partition==part),"row_index"].to_numpy()
            np.testing.assert_array_equal(ix,d.index.to_numpy())
    splits={name:(subset(tr,TRAIN_LIMIT,c["seed"]),subset(va,VALIDATION_LIMIT,c["seed"]),te) for name,(tr,va,te) in splits.items()}
    return c,b,splits

def rank_shard(name,chunk,out):
    c,b,splits=inputs()
    _,va,_=splits[name]
    x=va[FEATURES].copy(); y=va.label
    model=b["models"][name]
    base=accuracy_score(y,model.predict(x))
    rows=[]
    for i in range(chunk*7,min(63,(chunk+1)*7)):
        f=FEATURES[i]; original=x[f].to_numpy().copy()
        rng=np.random.default_rng(np.random.SeedSequence([c["seed"],i,list(FILES).index(name)]))
        for repeat in range(50):
            x[f]=rng.permutation(original)
            score=accuracy_score(y,model.predict(x))
            rows.append(dict(model=name,feature=f,repeat=repeat,baseline=base,permuted_accuracy=score,importance=base-score))
        x[f]=original
        print(name,f,"complete",flush=True)
    pd.DataFrame(rows).to_csv(out/"rank.csv",index=False)

def combine_rank(root,out):
    d=pd.concat([pd.read_csv(p) for p in sorted(root.rglob("rank.csv"))],ignore_index=True)
    assert len(d)==3*63*50 and not d.duplicated(["model","feature","repeat"]).any()
    assert set(d.model)==set(FILES) and set(d.feature)==set(FEATURES) and set(d.repeat)==set(range(50))
    d.to_csv(out/"permutation_scores.csv",index=False)
    ranks={}
    for name in FILES:
        s=d[d.model==name].groupby("feature").importance.agg(["mean","std"]).reset_index().sort_values(["mean","feature"],ascending=[False,True])
        s.insert(0,"rank",range(1,64)); s.to_csv(out/f"ranking_{name}.csv",index=False)
        ranks[name]=s.feature.tolist()
    write_json(out/"rankings.json",ranks)

def individual(name,chunk,ranking,out):
    _,b,splits=inputs(); tr,va,_=splits[name]
    order=json.loads((ranking/"rankings.json").read_text())[name]
    rows=[]
    for k in range(chunk*3+1,min(63,(chunk+1)*3)+1):
        f=order[:k]
        if k==63:
            f=FEATURES
            m=b["models"][name]
        else:
            m=fit(tr,f,b["parameters"][name])
        score=accuracy_score(va.label,m.predict(va[f]))
        rows.append(dict(model=name,features=k,validation_accuracy=score))
        # Metrics suffice for reproducing the plots; the full model is already archived.
        print(name,k,score,flush=True)
    pd.DataFrame(rows).to_csv(out/"individual.csv",index=False)

def combine_individual(root,ranking,out):
    d=pd.concat([pd.read_csv(p) for p in sorted(root.rglob("individual.csv"))],ignore_index=True)
    assert len(d)==3*63 and not d.duplicated(["model","features"]).any()
    ranks=json.loads((ranking/"rankings.json").read_text()); gains={}
    for name in FILES:
        s=d[d.model==name].sort_values("features")
        assert s.features.tolist()==list(range(1,64))
        gains[name]=np.diff(np.r_[0,s.validation_accuracy]).tolist()
    order=consensus_order(ranks,gains)
    assert len(order)==63 and set(order)==set(FEATURES)
    write_json(out/"consensus_order.json",order)
    d=d.sort_values(["model","features"])
    d["accuracy_gain"]=d.groupby("model").validation_accuracy.diff().fillna(d.validation_accuracy)
    d.to_csv(out/"individual_ablation.csv",index=False)
    pd.DataFrame({"rank":range(1,64),"feature":order}).to_csv(out/"consensus_order.csv",index=False)

def reduced(chunk,consensus,out):
    c,b,splits=inputs(); order=json.loads((consensus/"consensus_order.json").read_text())
    val=cascade_set(splits,1); test=cascade_set(splits,2)
    rows=[]; reports={}
    for k in range(3+chunk*2,min(63,4+chunk*2)+1):
        f=order[:k] if k<63 else FEATURES
        models={}; row={"features":k}; report={}
        for name,(tr,va,te) in splits.items():
            m=b["models"][name] if k==63 else fit(tr,f,b["parameters"][name])
            models[name]=m
            row[name+"_validation"]=float(accuracy_score(va.label,m.predict(va[f])))
            pred=m.predict(te[f])
            report[name]=metrics(te.label,pred,[0,1],m.decision_function(te[f]))
            row[name+"_test"]=report[name]["accuracy"]
        row["cascade_validation"]=float(accuracy_score(val.entanglement,cascade_predict(models,val,f)))
        report["cascade"]=metrics(test.entanglement,cascade_predict(models,test,f),CLASSES)
        row["cascade_test"]=report["cascade"]["accuracy"]
        if k==63:
            baseline={name:metrics(te.label,b["models"][name].predict(te[FEATURES]),[0,1],b["models"][name].decision_function(te[FEATURES])) for name,(_,_,te) in splits.items()}
            baseline["cascade"]=metrics(test.entanglement,cascade_predict(b["models"],test,FEATURES),CLASSES)
            write_json(out/"full_training_baseline.json",baseline)
        reports[str(k)]=report; rows.append(row)
        # Avoid archiving hundreds of intermediate models.
        print(k,row,flush=True)
    pd.DataFrame(rows).to_csv(out/"reduced.csv",index=False); write_json(out/"metrics.json",reports)

def summarize(root,ranking,consensus,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d=pd.concat([pd.read_csv(p) for p in sorted(root.rglob("reduced.csv"))],ignore_index=True).sort_values("features")
    assert d.features.tolist()==list(range(3,64))
    reports={}
    for p in sorted(root.rglob("metrics.json")):
        m=json.loads(p.read_text()); assert not set(m)&set(reports); reports.update(m)
    assert set(reports)==set(map(str,range(3,64)))
    baseline_files=list(root.rglob("full_training_baseline.json"))
    assert len(baseline_files)==1
    baseline=json.loads(baseline_files[0].read_text())
    for n in (*FILES,"cascade"):
        np.testing.assert_allclose(d.loc[d.features==63,n+"_test"].iloc[0],baseline[n]["accuracy"],rtol=0,atol=1e-12)
    write_json(out/"full_training_baseline.json",baseline)
    d.to_csv(out/"consensus_ablation.csv",index=False); write_json(out/"consensus_metrics.json",reports)
    ind=pd.read_csv(consensus/"individual_ablation.csv")
    for name in FILES:
        x=ind[ind.model==name]; plt.plot(x.features,100*x.validation_accuracy,label=name+" individual (validation)",linestyle="--")
    plt.plot(d.features,100*d.cascade_validation,label="Cascade consensus (validation)")
    plt.xlabel("Pauli observables"); plt.ylabel("Accuracy (%)"); plt.legend(); plt.tight_layout(); plt.savefig(out/"accuracy_per_features_validation.png",dpi=220); plt.close()
    for name in (*FILES,"cascade"):
        plt.plot(d.features,100*d[name+"_test"],label=name)
    plt.xlabel("Shared Pauli observables"); plt.ylabel("Held-out test accuracy (%)"); plt.legend(); plt.tight_layout(); plt.savefig(out/"accuracy_per_features.png",dpi=220); plt.close()
    for name in FILES:
        x=ind[ind.model==name]; plt.plot(x.features.iloc[1:],100*x.accuracy_gain.iloc[1:],label=name)
    plt.xlabel("Rank of added observable"); plt.ylabel("Validation accuracy gain (pp)"); plt.legend(); plt.tight_layout(); plt.savefig(out/"fluctuations_in_accuracy.png",dpi=220); plt.close()
    lines=["# Fixed Mixed-B feature consensus (70k training)","50 permutations per observable on a fixed stratified 2,000-row validation subset. Ranking is reused from run 47915695486. All reduced models use the original 70,000 training rows and 15,000 validation rows per classifier, with full 15,000-row binary and 30,000-row cascade tests. At 63 features the original frozen full models are reused. Fixed hyperparameters. No OOD or noise.","","| Observables | GHZ | W | B | Cascade |","|---:|---:|---:|---:|---:|"]
    for k in (3,10,20,30,40,50,60,63):
        row=d[d.features==k].iloc[0]; lines.append("| "+str(k)+" | "+" | ".join(f"{row[n+'_test']:.2%}" for n in (*FILES,"cascade"))+" |")
    lines.extend(["","Original full-training baseline (70,000 training rows per classifier): "+", ".join(f"{n}: {baseline[n]['accuracy']:.2%}" for n in (*FILES,"cascade"))])
    (out/"summary.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("stage",choices=["rank","combine-rank","individual","combine-individual","reduced","summarize"]); p.add_argument("--model",choices=list(FILES)); p.add_argument("--chunk",type=int,default=0); p.add_argument("--root",type=Path); p.add_argument("--ranking",type=Path); p.add_argument("--consensus",type=Path); p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    if a.stage=="rank": rank_shard(a.model,a.chunk,a.out)
    elif a.stage=="combine-rank": combine_rank(a.root,a.out)
    elif a.stage=="individual": individual(a.model,a.chunk,a.ranking,a.out)
    elif a.stage=="combine-individual": combine_individual(a.root,a.ranking,a.out)
    elif a.stage=="reduced": reduced(a.chunk,a.consensus,a.out)
    else: summarize(a.root,a.ranking,a.consensus,a.out)
