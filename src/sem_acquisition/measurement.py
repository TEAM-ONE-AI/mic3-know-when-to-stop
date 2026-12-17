"""Fixed exploratory rank-normalized joint-view model. Outer held-out specimens never enter training."""
import sys, json, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, sobel
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from .core import Dataset, normalize, iou

VIEWS = ("bse_low","bse_high","se_low","se_high")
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
        f=joint(ds,r["roi"],(view,))
        xs.append(f.reshape(-1,f.shape[-1])[idx]);ys.append(y[idx])
    return fit(np.concatenate(xs),np.concatenate(ys).astype(float))
def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    ds=Dataset("data/processed")
    rows=[];cal=[];fits=[]
    for held,train,test in ds.folds():
        for view in ("bse_low","bse_high"):
            inner=[]
            # Reuse official folds to identify the two inner validation specimens.
            for inner_held,_,inner_test in ds.folds():
                if inner_held==held: continue
                ids={r["roi"] for r in inner_test}
                itr=[r for r in train if r["roi"] not in ids]
                iva=[r for r in train if r["roi"] in ids]
                assert itr and iva
                model=train_model(ds,itr,view)
                for r in iva:
                    prob=predict(joint(ds,r["roi"],(view,)),model)
                    target=float(ds.label(r["roi"]).mean())
                    inner.append([abs(float((prob>=t).mean())-target) for t in THRESHOLDS])
            losses=np.mean(inner,axis=0)
            # tie break closest to standard threshold
            k=min(range(len(THRESHOLDS)),key=lambda i:(losses[i],abs(THRESHOLDS[i]-.5)))
            threshold=float(THRESHOLDS[k])
            cal.append(dict(held=held,view=view,threshold=threshold,inner_mae_pp=(100*losses).tolist()))
            model=train_model(ds,train,view)
            fits.append(dict(held=held,view=view,center=model[0].tolist(),scale=model[1].tolist(),weights=model[2].tolist(),converged=model[3]))
            for r in test:
                prob=predict(joint(ds,r["roi"],(view,)),model)
                truth=ds.label(r["roi"])
                for name,t in (("fixed",.5),("nested",threshold)):
                    mask=prob>=t
                    rows.append(dict(specimen=held,roi=r["roi"],view=view,method=name,threshold=t,truth=float(truth.mean()),estimate=float(mask.mean()),iou=iou(mask,truth)))
            print("Completed",held,view,threshold,flush=True)
            (out/"checkpoint.json").write_text(json.dumps(dict(rows=rows,calibration=cal,fits=fits),indent=2))
    summary={}
    for view in ("bse_low","bse_high"):
        summary[view]={}
        for method in ("fixed","nested"):
            rr=[r for r in rows if r["view"]==view and r["method"]==method]
            err=np.array([r["estimate"]-r["truth"] for r in rr])*100
            summary[view][method]=dict(mae_pp=float(np.abs(err).mean()),bias_pp=float(err.mean()),mean_iou=float(np.mean([r["iou"] for r in rr])))
    (out/"results.json").write_text(json.dumps(dict(summary=summary,rows=rows,calibration=cal,fits=fits),indent=2))
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
