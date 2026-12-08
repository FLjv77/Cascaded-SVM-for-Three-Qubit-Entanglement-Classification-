"""Noise evaluation: distinguish original-label agreement from certified noisy labels."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import load
from noise import g, noisy, kraus, cascade_predict

CLASSES=["S","B","W","GHZ"]
TOL=1e-8

def rotate_with_refs(rng,rho,refs):
    u=g.kron3(*(g.haar_unitary(rng) for _ in range(3)))
    return u@rho@u.conj().T,[u@v@u.conj().T for v in refs]

def family(rng,c):
    # Same pure/mixed family probabilities and amplitude sampling as generate.py.
    if c=="S": return g.b_negative(rng),None,None
    if c=="B": return g.bi(rng),None,None
    if rng.random()<.5:
        idx=[1,2,4] if c=="W" else [0,7]
        if rng.random()<.5:
            coeff=np.ones(len(idx))/np.sqrt(len(idx))
        else:
            while True:
                coeff=g.haar_vector(rng,len(idx))
                if min(abs(coeff))>1e-5: break
        v=np.zeros(8,complex); v[idx]=coeff
        ref=g.projector(v)
        if c=="W":
            rho,refs=rotate_with_refs(rng,ref,[ref])
            return rho,refs[0],None
        v[idx]=coeff/abs(coeff)/np.sqrt(2)
        rho,refs=rotate_with_refs(rng,ref,[g.projector(v)])
        return rho,None,refs[0]
    if c=="W":
        a=rng.uniform(g.ALPHA_C+g.ALPHA_MARGIN,1)
        rho,refs=rotate_with_refs(rng,a*g.W+(1-a)*np.eye(8)/8,[g.W])
        return rho,refs[0],None
    e=rng.uniform(0,g.EPSILON_C-g.EPSILON_MARGIN)
    rho,refs=rotate_with_refs(rng,(1-e)*g.GHZ+e*g.W,[g.GHZ])
    return rho,None,refs[0]

def biseparable_overlap(ref):
    # For pure reference, maximum squared overlap with B is largest
    # squared Schmidt coefficient across all three cuts.
    vals,vecs=np.linalg.eigh(ref)
    v=vecs[:,-1].reshape(2,2,2)
    return max(float(np.linalg.svd(np.moveaxis(v,q,0).reshape(2,4),compute_uv=False)[0]**2) for q in range(3))

def certify(rho,initial,p,features,wref,ghzref,wbound):
    ppt=min(g.ppt_min_three(rho,q) for q in range(3))
    l1=float(np.sum(np.abs(features)))
    wf=float(np.trace(rho@wref).real) if wref is not None else np.nan
    gf=float(np.trace(rho@ghzref).real) if ghzref is not None else np.nan
    if p==0: label,method=initial,"initial_construction"
    elif initial=="S": label,method="S","local_channel_preserves_S"
    elif l1<1-TOL: label,method="S","pauli_l1_separable"
    elif initial=="B":
        # Every B sample here is product across one cut; local channels
        # preserve that factorization. PPT of the two-qubit factor is exact.
        if ppt<-TOL: label,method="B","product_cut_NPT"
        elif ppt>=-TOL:
            # At exact numerical boundary only classify if reconstructed
            # two-qubit factor has strictly positive partial transpose.
            pair_min=[]
            for q in range(3):
                others=[j for j in range(3) if j!=q]
                ordered=g.permute(rho,[q]+others).reshape(2,4,2,4)
                single=np.trace(ordered,axis1=1,axis2=3)
                pair=np.trace(ordered,axis1=0,axis2=2)
                if np.max(np.abs(ordered.reshape(8,8)-np.kron(single,pair)))<1e-10:
                    pair_min.append(float(np.linalg.eigvalsh(g.partial_transpose(pair))[0]))
            if any(x>TOL for x in pair_min): label,method="S","product_cut_two_qubit_PPT"
            else: label,method=None,"uncertain"
        else: label,method=None,"uncertain"
    elif initial=="W" and wf>wbound+TOL: label,method="W","W_upper_bound_and_GME_witness"
    elif initial=="GHZ" and gf>.75+TOL: label,method="GHZ","GHZ_fidelity_witness"
    else: label,method=None,"uncertain"
    return label,method,ppt,l1,wf,gf

def run(model,n,seed,out):
    b=load(model); rng=np.random.default_rng(seed)
    states=[]
    for c in CLASSES:
        for i in range(n):
            rho,wref,ghzref=family(rng,c)
            states.append((c,i,rho,wref,ghzref,biseparable_overlap(wref) if wref is not None else np.nan))
    out.mkdir(parents=True,exist_ok=False)
    rows=[]; detail=[]
    for channel in ("amplitude","phase","depolarizing"):
        for p in np.arange(51)/100:
            x=[]; certificates=[]
            for c,i,rho,wref,ghzref,wbound in states:
                q=noisy(rho,channel,p); f=g.features(q); x.append(f)
                certificates.append(certify(q,c,p,f,wref,ghzref,wbound))
            pred=cascade_predict(b["models"],pd.DataFrame(x,columns=g.LABELS),b["features"])
            truth=np.array([s[0] for s in states]); certified=np.array([v[0] or "" for v in certificates])
            for group in ["all"]+CLASSES:
                mask=np.ones(len(truth),bool) if group=="all" else truth==group
                known=mask&(certified!=""); count=int(known.sum()); total=int(mask.sum())
                correct=int(np.sum(known&(pred==certified)))
                rows.append(dict(channel=channel,strength=p,initial_class=group,n=total,n_certified=count,
                    coverage=count/total,original_label_agreement=float(np.mean(pred[mask]==truth[mask])),
                    certified_accuracy=correct/count if count else None,
                    accuracy_lower_bound=correct/total,accuracy_upper_bound=(correct+total-count)/total,
                    certified_changed=int(np.sum(known&(certified!=truth)))))
            for (c,i,_,_,_,wbound),v,pr in zip(states,certificates,pred):
                label,method,ppt,l1,wf,gf=v
                detail.append(dict(channel=channel,strength=p,initial_class=c,sample=i,prediction=pr,
                    certified_class=label,certificate=method,ppt_min=ppt,pauli_l1=l1,w_fidelity=wf,
                    w_biseparable_bound=wbound,ghz_fidelity=gf))
        print(channel,"complete",flush=True)
    d=pd.DataFrame(rows); d.to_csv(out/"noise_certified.csv",index=False)
    pd.DataFrame(detail).to_csv(out/"noise_sample_certificates.csv",index=False)
    old=d[d.initial_class=="all"][["channel","strength","n","original_label_agreement"]].copy()
    for c in CLASSES: old[c+"_agreement"]=d[d.initial_class==c].original_label_agreement.to_numpy()
    old.to_csv(out/"noise.csv",index=False)
    (out/"metadata.json").write_text(json.dumps(dict(seed=seed,samples_per_class=n,model=str(model),strengths="0:0.01:0.5",
        b_sampling="single-cut product biseparable, same as previous noise experiment",
        unknown="not counted in certified accuracy; bounds include unknowns",
        witness_references="known preparation, never SVM predictions"),indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for field,name,y in [("original_label_agreement","accuracy_noisy","Original-label agreement"),
                         ("certified_accuracy","certified_noise_accuracy","Accuracy on certified subset"),
                         ("coverage","noise_certificate_coverage","Certified fraction")]:
        for channel in ("amplitude","phase","depolarizing"):
            a=d[(d.channel==channel)&(d.initial_class=="all")]
            plt.plot(a.strength,100*a[field],label=channel)
        plt.xlabel("Noise strength"); plt.ylabel(y+" (%)"); plt.ylim(0,101); plt.legend(); plt.tight_layout()
        plt.savefig(out/(name+".png"),dpi=220); plt.close()
    print(d[(d.initial_class=="all")&d.strength.isin([0,.1,.3,.5])].to_string(index=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--model",required=True); p.add_argument("--samples-per-class",type=int,default=100); p.add_argument("--seed",type=int,default=3027); p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(); assert a.samples_per_class>0
    run(a.model,a.samples_per_class,a.seed,a.out)
