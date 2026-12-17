"""Frozen-cache diagnostic and policy evaluation; no fitting of segmentation models."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import json, hashlib, itertools, collections, math, sys, time
from pathlib import Path
import numpy as np
V=('BSE_low','BSE_high','SE_low','SE_high')
SUB=[tuple(v for i,v in enumerate(V) if n&(1<<i)) for n in range(1,16,2)]
KEY=lambda s: '+'.join(s)
ADD=lambda s,a: tuple(v for v in V if v in s or v==a)
HASH='257e69bf5185cd203995100e414891ce81f707c1fe43d5567ebd1fa406f5c079'
FEATURES=['estimate','view_range','rank_dino_fraction_disagreement','rank_dino_pixel_disagreement','mean_ambiguity','mean_threshold_sensitivity','mean_contrast_p95_p05','mean_neighbor_difference','mean_saturation']
TARGETS=['abs_error_pp','failure','abs_error_gain_pp','failure_gain','rescue','harm']
# Fixed specifications written before this run: two training regimes, no tuning.
ALPHA=4.0
POINTS=[(.35,.03),(.50,.03),(.65,.03),(.50,.01),(.50,.10)]
SEEDS=list(range(100))
def atomic(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def obs(r,tag,s,scope):
    # Only observed-view quantities. No truth, Dice, IoU, sample identities or future view predictions.
    vals=[]; f=[]
    for v in s:
        q=r['views'][v]; pp=q['predictions'][tag]; ps=[pp[a+'_'+scope] for a in ('rank','dino')]
        vals.append(np.mean([p['fractions'][10] for p in ps]))
        d=pp['disagreement_'+scope]; z=q['diagnostics']
        f.append([d['fraction'],d['hard'],np.mean([p['ambiguity'] for p in ps]),np.mean([p['fractions'][6]-p['fractions'][14] for p in ps]),z[3]-z[2],(z[4]+z[5])/2,z[6]])
    return np.array([np.mean(vals),np.ptp(vals),*np.mean(f,axis=0)],float)
def costs(r):
    # The configured costs are known before acquisition; image values are not.
    return {v:r['views'][v]['dwell']*math.prod(r['views'][v]['shape']) for v in V}
def error(r,tag,s,scope):return 100*abs(obs(r,tag,s,scope)[0]-r['truth'])
def labels(r,tag,s,scope,a=None):
    e=error(r,tag,s,scope); b=float(e>5+1e-10)
    if a is None:return [e,b]
    ee=error(r,tag,ADD(s,a),scope);bb=float(ee>5+1e-10)
    return [e,b,e-ee,b-bb,b*(1-bb),(1-b)*bb]
def weights(rows):
    c=collections.Counter(r['group']['mask_identity'] for r in rows)
    return np.array([1/c[r['group']['mask_identity']] for r in rows])
def fit(x,y,w):
    mu=np.average(x,axis=0,weights=w); sd=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=w)),.005)
    z=np.clip((x-mu)/sd,-6,6); zm=np.average(z,axis=0,weights=w); z-=zm
    ym=np.average(y,axis=0,weights=w); A=z.T@(w[:,None]*z)+ALPHA*np.eye(x.shape[1])
    coef=np.linalg.solve(A,z.T@(w[:,None]*(y-ym)))
    return (mu,sd,zm,ym,coef)
def predict(m,x,method):
    mu,sd,zm,ym,coef=m
    return ym if method=='prior' else ym+(np.clip((x-mu)/sd,-6,6)-zm)@coef
def corr(a,b,w):
    a=np.asarray(a); b=np.asarray(b);a=a-np.average(a,weights=w);b=b-np.average(b,weights=w)
    den=np.sqrt(np.sum(w*a*a)*np.sum(w*b*b))
    return float(np.sum(w*a*b)/den) if den>1e-12 else None
def auc(y,p,w):
    y=np.asarray(y,dtype=bool);p=np.asarray(p);w=np.asarray(w)
    if not y.any() or y.all():return None
    d=p[y,None]-p[None,~y];m=w[y,None]*w[None,~y]
    return float(np.sum(m*((d>0)+.5*(d==0)))/np.sum(m))
def metric(rr):
    w=np.array([r['w'] for r in rr]); a=np.array([r['accepted'] for r in rr],bool)
    e=np.array([r['error_pp'] for r in rr]); wrong=e>5+1e-10
    init=np.array([r['initial_error_pp'] for r in rr])>5+1e-10
    c=np.array([r['relative_cost'] for r in rr]); raw=np.array([r['cost'] for r in rr])
    up=np.array([len(r['acquired'])>1 for r in rr])
    def avg(x,wt):return float(np.average(x,weights=wt)) if len(x) and wt.sum()>0 else None
    def stats(w):
        return dict(mae_pp=avg(e,w),accepted_mae_pp=avg(e[a],w[a]),coverage=avg(a,w),wrong_accepted=avg(wrong[a],w[a]),wrong_all=avg(wrong&a,w),cost_relative=avg(c,w),cost_raw=avg(raw,w))
    return dict(n=len(rr),accepted=int(a.sum()),wrong=int((wrong&a).sum()),upgraded=int(up.sum()),extra_views=sum(len(r['acquired'])-1 for r in rr),rescues=int((init&~wrong&a&up).sum()),harms=int((~init&wrong&a&up).sum()),pooled=stats(np.ones(len(rr))),roi_macro=stats(w))
def diagnostics(rr):
    w=np.array([r['w'] for r in rr]); y=np.array([r['y'] for r in rr]); p=np.array([r['p'] for r in rr])
    def avg(a):return float(np.average(a,weights=w))
    ans={}
    for i,name in enumerate(TARGETS[:y.shape[1]]):
        a,b=y[:,i],p[:,i]
        ans[name]={'mean_actual':avg(a),'mean_pred':avg(b),'mae':avg(abs(a-b)),'pearson':corr(a,b,w)}
        if name in ('failure','rescue','harm'):ans[name].update(brier=avg((a-np.clip(b,0,1))**2),auc=auc(a,b,w))
    if y.shape[1]==2:
        x=np.array([r['x'] for r in rr]);ans['feature_vs_error']={f:corr(x[:,i],y[:,0],w) for i,f in enumerate(FEATURES)}
        ans['risk_coverage']=[]
        for frac in (.25,.5,.75,1.):
            ix=np.argsort(p[:,1],kind='stable'); c=np.cumsum(w[ix]); n=max(1,np.searchsorted(c,frac*w.sum())+1); ii=ix[:n]
            ans['risk_coverage'].append(dict(target=frac,actual=float(w[ii].sum()/w.sum()),wrong=float(np.average(y[ii,1],weights=w[ii])),mae=float(np.average(y[ii,0],weights=w[ii]))))
    return ans
def replay(r,tag,scope,method,models,penalty,lam,limit):
    s=(V[0],);c=costs(r);trace=[]
    while True:
        x=obs(r,tag,s,scope); pc=predict(models[s,None],x,method); risk=float(np.clip(pc[1],0,1))
        choices=[(risk,0,'accept'),(penalty,1,'abstain')];nexts={}
        if len(s)<limit:
            for a in V:
                if a in s:continue
                q=predict(models[s,a],x,method); nxt=float(np.clip(risk-q[3],0,1))
                u=nxt+lam*c[a]/c[V[0]];choices.append((u,2,a));nexts[a]={'risk':nxt,'gain_pp':float(q[2]),'failure_gain':float(q[3]),'utility':u}
        _,_,act=min(choices);trace.append(dict(observed=list(s),risk=risk,current_error_pp=float(max(0,pc[0])),action=act,candidates=nexts))
        if act in ('accept','abstain'):return s,act=='accept',trace
        s=ADD(s,act)
def main(source,out):
    start=time.perf_counter();raw=source.read_bytes();assert hashlib.sha256(raw).hexdigest()==HASH
    data=json.loads(raw);rows=data['rows'];ss=sorted({r['group']['sample'] for r in rows})
    assert len(rows)==133 and len(ss)==3 and len({r['group']['mask_identity'] for r in rows})==12 and sum(r['official'] for r in rows)==12
    summaries=[];diag_rows=[];traces=[];audits=[];fold_models=[]
    for scope in ('official','extended'):
      population=[r for r in rows if scope=='extended' or r['official']]
      for held in ss:
        tr=[r for r in population if r['group']['sample']!=held];te=[r for r in population if r['group']['sample']==held];others=[s for s in ss if s!=held]
        assert not {r['group']['mask_identity'] for r in tr}&{r['group']['mask_identity'] for r in te}
        tags=['single_'+next(s for s in others if s!=r['group']['sample']) for r in tr];tag='outer_'+held
        for v in V:
          for a in ('rank','dino'):
            for r,t in zip(tr,tags):
              fitobj=data['fits'][v][a+'_'+scope+'|'+t]; assert fitobj['train_samples']==[t[7:]] and held not in fitobj['train_samples'] and r['views'][v]['id'] not in fitobj['train_ids']
            assert data['fits'][v][a+'_'+scope+'|'+tag]['train_samples']==others
        w=weights(tr); tw=weights(te);models={}
        for s in SUB:
          x=np.array([obs(r,t,s,scope) for r,t in zip(tr,tags)])
          for a in (None,*[a for a in V if a not in s]):
            y=np.array([labels(r,t,s,scope,a) for r,t in zip(tr,tags)])
            model=fit(x,y,w); models[s,a]=model
            fold_models.append(dict(scope=scope,held=held,subset=KEY(s),action=a,parameters=[v.tolist() for v in model]))
            for r,ww in zip(te,tw):
              xx=obs(r,tag,s,scope)
              # Redact all unobserved values and all label-bearing fields; features must agree exactly.
              stripped={'views':{}}
              for v in s:
                q=r['views'][v]; pp=q['predictions'][tag]
                stripped['views'][v]={'diagnostics':q['diagnostics'],'predictions':{tag:{k:{a:b for a,b in p.items() if a not in ('dice','iou')} for k,p in pp.items()}}}
              assert np.array_equal(xx,obs(stripped,tag,s,scope))
              for method in ('prior','ridge'):
                pp=predict(model,xx,method);diag_rows.append(dict(scope=scope,held=held,official=r['official'],id=r['group_id'],subset=KEY(s),action=a,method=method,w=float(ww),x=xx.tolist(),y=labels(r,tag,s,scope,a),p=pp.tolist()))
        audits.append(dict(scope=scope,held=held,train=len(tr),test=len(te),train_roi=len(set(r['group']['mask_identity'] for r in tr)),test_roi=len(set(r['group']['mask_identity'] for r in te)),train_states=others))
        for method in ('prior','ridge'):
          for penalty,lam in POINTS:
            for limit in (1,2,4):
              for r,ww in zip(te,tw):
                s,accepted,trace=replay(r,tag,scope,method,models,penalty,lam,limit)
                # Evaluation only after the replay decision finishes.
                c=costs(r);e=error(r,tag,s,scope);e0=error(r,tag,(V[0],),scope)
                traces.append(dict(scope=scope,held=held,official=r['official'],id=r['group_id'],w=float(ww),method=method,penalty=penalty,lam=lam,limit=limit,acquired=list(s),accepted=accepted,initial_error_pp=e0,error_pp=e,cost=sum(c[v] for v in s),relative_cost=sum(c[v] for v in s)/c[V[0]],trace=trace))
        print(scope,held,'complete',flush=True)
    byid={r['group_id']:r for r in rows}
    evaluated={(scope,r['group_id'],s):error(r,'outer_'+r['group']['sample'],s,scope) for scope in ('official','extended') for r in rows for s in SUB}
    # Exact cost/coverage random permutation of chosen subset and accept flag, within identical cost vectors and specimen.
    for scope in ('official','extended'):
      for official_only in ((True,) if scope=='official' else (False,True)):
        tt=[r for r in traces if r['scope']==scope and (not official_only or r['official'])]
        for method in ('prior','ridge'):
          for penalty,lam in POINTS:
            for limit in (1,2,4):
              rr=[r for r in tt if (r['method'],r['penalty'],r['lam'],r['limit'])==(method,penalty,lam,limit)]
              # Reweight within the named report population.
              w=weights([byid[r['id']] for r in rr]); rr=[dict(r,w=float(ww)) for r,ww in zip(rr,w)]
              base=metric(rr); strata=collections.defaultdict(list)
              for i,r in enumerate(rr):strata[(r['held'],tuple(costs(byid[r['id']]).values()))].append(i)
              sims=[]
              for seed in SEEDS:
                rng=np.random.default_rng(seed);q=[None]*len(rr)
                for ii in strata.values():
                  for dst,src in zip(ii,rng.permutation(ii)):
                    t=rr[dst];a=rr[src];r=byid[t['id']];s=tuple(a['acquired']);c=costs(r)
                    q[dst]=dict(t,acquired=list(s),accepted=a['accepted'],error_pp=evaluated[scope,t['id'],s],cost=sum(c[v] for v in s),relative_cost=sum(c[v] for v in s)/c[V[0]])
                z=metric(q);assert abs(z['pooled']['cost_relative']-base['pooled']['cost_relative'])<1e-9 and abs(z['pooled']['cost_raw']-base['pooled']['cost_raw'])<1e-6 and z['accepted']==base['accepted']; sims.append(z)
              def dist(k): 
                arr=[m['pooled'][k] for m in sims if m['pooled'][k] is not None]
                return dict(mean=float(np.mean(arr)),q05=float(np.quantile(arr,.05)),q95=float(np.quantile(arr,.95))) if arr else None
              summaries.append(dict(scope=scope,official_only=official_only,method=method,penalty=penalty,lam=lam,limit=limit,metrics=base,per_state={h:metric([r for r in rr if r['held']==h]) for h in ss},random=dict(draws=len(sims),nontrivial_strata=sum(len({(tuple(rr[i]['acquired']),rr[i]['accepted']) for i in ii})>1 for ii in strata.values()),**{k:dist(k) for k in ('accepted_mae_pp','wrong_accepted','wrong_all','mae_pp')})))
    ds=[]
    groups=collections.defaultdict(list)
    for r in diag_rows:
        groups[(r['scope'],r['held'],r['subset'],r['action'],r['method'])].append(r)
        groups[(r['scope'],'ALL',r['subset'],r['action'],r['method'])].append(r)
    for k,rr in groups.items():ds.append(dict(scope=k[0],held=k[1],subset=k[2],action=k[3],method=k[4],n=len(rr),metrics=diagnostics(rr)))
    atomic(out/'summary.json',dict(source_sha256=HASH,features=FEATURES,targets=TARGETS,alpha=ALPHA,points=POINTS,seeds=SEEDS,fold_audit=audits,diagnostics=ds,policies=summaries,elapsed=time.perf_counter()-start))
    atomic(out/'diagnostic_rows.json',diag_rows);atomic(out/'policy_traces.json',traces);atomic(out/'models.json',fold_models)
    print('Complete',len(diag_rows),'diagnostics',len(traces),'traces',time.perf_counter()-start,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
