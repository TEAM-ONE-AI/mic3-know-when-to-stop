"""Fixed exploratory rank-normalized joint-view model. Outer held-out specimens never enter training."""
import sys, json, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, sobel
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from .core import Dataset, normalize, iou

VIEWS = ("bse_low","bse_high","se_low","se_high","low_pair","bse_pair","se_high_pair")
COMBOS = {"bse_low":("bse_low",),"low_pair":("bse_low","se_low"),"bse_pair":("bse_low","bse_high"),"se_high_pair":("bse_low","se_high")}
SETS = {v:(v,) for v in VIEWS}
SETS.update(both_low=("bse_low","se_low"))
def features(image):
    raw=normalize(image).astype(np.float32)
    a=(rankdata(raw.ravel(),method="average").reshape(raw.shape)/raw.size).astype(np.float32)
    cols=[a]
    for sigma in (1,3,9,24):
        m=gaussian_filter(a,sigma)
        sd=np.sqrt(np.maximum(gaussian_filter(a*a,sigma)-m*m,0))
        g=np.hypot(sobel(m,axis=0),sobel(m,axis=1))/8
        cols.extend((m,sd,g,a-m))
    return np.stack(cols,axis=-1)
def design(x):
    # bounded nonlinear basis, no cross-pixel or label-derived information
    return x
def fit(x,y):
    center=x.mean(0); scale=np.maximum(x.std(0),1e-4)
    a=np.column_stack((np.ones(len(x)),design((x-center)/scale))).astype(np.float64)
    def loss(w):
        z=a@w
        return (np.mean(np.logaddexp(0,z)-y*z)+0.005*np.dot(w[1:],w[1:]),
                a.T@(expit(z)-y)/len(y)+np.r_[0,0.01*w[1:]])
    r=minimize(loss,np.zeros(a.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":200})
    if not np.isfinite(r.fun): raise RuntimeError("Nonfinite fit")
    return center,scale,r.x,bool(r.success)
def predict(f,model):
    center,scale,w,_=model
    flat=f.reshape(-1,f.shape[-1]); result=np.empty(len(flat),np.float32)
    for i in range(0,len(flat),32768):
        a=design((flat[i:i+32768]-center)/scale)
        result[i:i+32768]=expit(w[0]+a@w[1:])
    return result.reshape(f.shape[:-1])
def joint(ds,roi,views):
    return np.concatenate([features(ds.image(roi,v)) for v in views],axis=-1)

THRESHOLDS=np.linspace(.25,.65,17)
def train_model(ds,train,view):
    rng=np.random.default_rng(2026+VIEWS.index(view))
    xs=[];ys=[]
    for r in train:
        y=ds.label(r["roi"]).ravel()
        idx=rng.choice(len(y),size=min(12000,len(y)),replace=False)
        f=joint(ds,r["roi"],COMBOS[view])
        xs.append(f.reshape(-1,f.shape[-1])[idx]);ys.append(y[idx])
    return fit(np.concatenate(xs),np.concatenate(ys).astype(float))

from .core import Replay
ACTIONS={"low_pair":"se_low","bse_pair":"bse_high","se_high_pair":"se_high"}
def diag(im,p,t):
    a=normalize(im)
    return np.array([np.mean(np.abs(p-t)<.1),np.mean(p>=t),np.std(a-gaussian_filter(a,1)),a.std(),np.mean(p>=t-.05)-np.mean(p>=t+.05),np.mean(np.abs(p-.5)<.2)])
def ridge(x,y):
    m=x.mean(0); sd=np.maximum(x.std(0),1e-6); a=(x-m)/sd
    w=np.linalg.solve(a.T@a+10*np.eye(a.shape[1]),a.T@(y-y.mean(0)))
    return m,sd,w,y.mean(0)
def score(x,fit):
    m,sd,w,b=fit
    return np.maximum(0,b+((x-m)/sd)@w)
def metrics(rows):
    e=np.array([r['error'] for r in rows if r['accept']]); n=len(rows)
    return dict(coverage=len(e)/n,accepted_mae_pp=float(e.mean()) if len(e) else None,wrong_stop_rate_accepted=float(np.mean(e>5)) if len(e) else None,wrong_stop_rate_all=float(np.sum(e>5)/n),mean_cost=float(np.mean([r['cost'] for r in rows])))
def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    ds=Dataset('data/processed'); assert not ds.synthetic
    keys=list(COMBOS); rows=[]; cal=[]; oracle=[]; random_trials=[]
    for held,train,test in ds.folds():
        inner={k:{} for k in keys}; base_diag={}
        for ih,_,iv in ds.folds():
            if ih==held: continue
            ids={r['roi'] for r in iv}; itr=[r for r in train if r['roi'] not in ids]; iva=[r for r in train if r['roi'] in ids]
            for k in keys:
                model=train_model(ds,itr,k)
                for r in iva:
                    roi=r['roi']; p=predict(joint(ds,roi,COMBOS[k]),model); truth=float(ds.label(roi).mean())
                    inner[k][roi]=(np.array([float((p>=t).mean()) for t in THRESHOLDS]),truth)
                    if k=='bse_low': base_diag[roi]=np.stack([diag(ds.image(roi,'bse_low'),p,t) for t in THRESHOLDS])
        ids=sorted(base_diag); thresholds={}; errors=[]; models={}
        for k in keys:
            err=np.array([100*np.abs(inner[k][i][0]-inner[k][i][1]) for i in ids]); loss=err.mean(0)
            idx=min(range(len(THRESHOLDS)),key=lambda i:(loss[i],abs(THRESHOLDS[i]-.5)))
            thresholds[k]=float(THRESHOLDS[idx]); errors.append(err[:,idx]);models[k]=train_model(ds,train,k)
            if k=='bse_low': x=np.array([base_diag[i][idx] for i in ids])
        risk=ridge(x,np.stack(errors,axis=1));cal.append(dict(held=held,thresholds=thresholds,training_rois=ids,training_errors=np.stack(errors,axis=1).tolist(),risk=[np.asarray(v).tolist() for v in risk]))
        fold=[]
        for r in test:
            # Policy sees initial image and metadata only; no reference or unrequested view.
            replay=Replay(r,ds.image); im=replay.request('bse_low').image; p=predict(features(im),models['bse_low']); t=thresholds['bse_low']; risks=score(diag(im,p,t),risk)
            base=float((p>=t).mean()); costs={k:float(replay.available[v]/replay.available['bse_low']) for k,v in ACTIONS.items()}
            candidates=[k for k in ACTIONS if risks[keys.index(k)]<=5 and risks[0]-risks[keys.index(k)]>=1]
            chosen='bse_low' if risks[0]<=5 or not candidates else min(candidates,key=lambda k:(costs[k],risks[keys.index(k)]))
            accept=bool(risks[keys.index(chosen)]<=5); estimate=base
            if chosen!='bse_low':
                extra=replay.request(ACTIONS[chosen]).image
                estimate=float((predict(np.concatenate([features(im),features(extra)],axis=-1),models[chosen])>=thresholds[chosen]).mean())
            # Evaluation only after the decision is fixed. Counterfactual images never enter the policy.
            truth=float(ds.label(r['roi']).mean()); base_cost=float(r['views']['bse_low']['dwell_s']*1e6*np.prod(r['crop_yxhw'][-2:]));
            cf={'bse_low':dict(error=100*abs(base-truth),cost=base_cost)}
            for k in ACTIONS:
                f=joint(ds,r['roi'],COMBOS[k]); est=float((predict(f,models[k])>=thresholds[k]).mean()); cf[k]=dict(error=100*abs(est-truth),cost=base_cost*(1+costs[k]))
            row=dict(held=held,roi=r['roi'],chosen=chosen,accept=accept,estimate=estimate,truth=truth,error=100*abs(estimate-truth),cost=float(replay.cost),risks=dict(zip(keys,risks.tolist())),counterfactual=cf)
            fold.append(row);rows.append(row)
        (out/'checkpoint.json').write_text(json.dumps(dict(rows=rows,calibration=cal),indent=2));print('Completed',held,flush=True)
    summary={'adaptive':metrics(rows)}
    for k in keys: summary['always_'+k]=metrics([dict(**r['counterfactual'][k],accept=True) for r in rows])
    summary['base_risk_gate']=metrics([dict(**r['counterfactual']['bse_low'],accept=r['risks']['bse_low']<=5) for r in rows])
    # Shuffle action/accept pairs within each held specimen, retaining counts and acceptance coverage.
    rng=np.random.default_rng(2026)
    for _ in range(500):
        trial=[]
        for held in sorted({r['held'] for r in rows}):
            rr=[r for r in rows if r['held']==held]; perm=rng.permutation(len(rr))
            for r,i in zip(rr,perm):
                policy=rr[i];trial.append(dict(**r['counterfactual'][policy['chosen']],accept=policy['accept']))
        random_trials.append(metrics(trial))
    summary['matched_action_count_random']={k:float(np.mean([v[k] for v in random_trials if v[k] is not None])) if any(v[k] is not None for v in random_trials) else None for k in random_trials[0]}
    summary['oracle_min_error_all_accept']=metrics([dict(**min(r['counterfactual'].values(),key=lambda v:v['error']),accept=True) for r in rows])
    (out/'results.json').write_text(json.dumps(dict(summary=summary,rows=rows,calibration=cal,limitations='Exploratory 3 specimens; expected error not calibrated confidence; one extra observation maximum; random matched action counts not necessarily exact pixel-weighted costs; oracle uses reference and unavailable observations, not deployable.'),indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
