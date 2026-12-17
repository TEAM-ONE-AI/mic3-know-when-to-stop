"""Held-state training-support comparison; frozen uncertainty and training support caches only."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,math,hashlib,collections
from pathlib import Path
import numpy as np
from .paths import ROOT as R
from . import direct_benefit as base
H='257e69bf5185cd203995100e414891ce81f707c1fe43d5567ebd1fa406f5c079'
F='2b468927770487cec8f9f0e9d4166db70ceec4dfff4fec6d7394b501ff450f4a'
D='101354a604df9a66c482133de41ca9bfbbdc3dddff0833c097d598e5c1d96e35'
SUP='6033fb62bd0cbdefac70302892cd755029281fcf2b9ef7ae96c1a480389dd2b0'
PROT='18451f6f69d648f58df2110326dcfc833421ff3b630be88427412bb1c50a6b44'
LOW=('BSE_low',);PAIR=('BSE_low','SE_low');SUB=(LOW,PAIR);ACTION='SE_low'
SPATIAL=['local_disagreement_rms','local_disagreement_cancellation','bulk_disagreement','high_block_ambiguity','predicted_phase_contrast']
PERTURB=['rank_blur_0.8_fraction_delta','rank_noise_sd2_fraction_delta','dino_blur_0.8_fraction_delta','dino_noise_sd2_fraction_delta']
SUPPORT_GLOBAL=['support_mean_distance','support_dispersion_distance']
SUPPORT_PROTO=['support_patch_distance','support_prototype_margin','support_dino_prototype_disagreement','support_rank_prototype_disagreement']
SUPPORT=SUPPORT_GLOBAL+SUPPORT_PROTO
METHODS={'prior':[],'base':[],'spatial':SPATIAL,'support_global':SUPPORT_GLOBAL,'support_proto':SUPPORT_PROTO,'support_all':SUPPORT,'spatial_support':SPATIAL+SUPPORT}
def read(p,h):
 b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==h;return json.loads(b)
def atomic(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def key(s):return '+'.join(s)
def avg(z,w):
 return float(np.average(z,weights=w)) if len(z) and np.sum(w)>0 else None
def weighted_rows(rows):
 c=collections.Counter(r['group']['mask_identity'] for r in rows);return np.array([1/c[r['group']['mask_identity']] for r in rows],float)
def metrics(rows):
 w=np.array([r['w'] for r in rows]);err=np.array([r['error_pp'] for r in rows]);e0=np.array([r['initial_error_pp'] for r in rows]);accepted=np.array([r['accepted'] for r in rows],bool);wrong=err>5+1e-10;bad=e0>5+1e-10;cost=np.array([r['relative_cost'] for r in rows]);raw=np.array([r['pixel_microseconds'] for r in rows]);up=np.array([r['acquired'] for r in rows],bool)
 def f(w):return dict(all_mae_pp=avg(err,w),accepted_mae_pp=avg(err[accepted],w[accepted]),coverage=avg(accepted,w),wrong_accepted=avg(wrong[accepted],w[accepted]),wrong_all=avg(wrong&accepted,w),relative_cost=avg(cost,w),pixel_microseconds=avg(raw,w))
 return dict(n=len(rows),accepted=int(accepted.sum()),wrong=int((accepted&wrong).sum()),upgraded=int(up.sum()),rescues=int((bad&~wrong&accepted&up).sum()),harms=int((~bad&wrong&accepted&up).sum()),pooled=f(np.ones(len(rows))),roi_macro=f(w))
def diagnostic(rr,features):
 w=np.array([r['w'] for r in rr]);y=np.array([r['y'] for r in rr]);p=np.array([r['p'] for r in rr]);x=np.array([r['x'] for r in rr])
 # Base diagnostics assumes nine feature names; compute declared model correlation for all columns.
 d={}
 for i,k in enumerate(base.TARGETS[:y.shape[1]]):
  a,b=y[:,i],p[:,i];d[k]=dict(mean_actual=avg(a,w),mean_predicted=avg(b,w),mae=avg(abs(a-b),w),pearson=base.corr(a,b,w))
  if k in ('failure','rescue','harm'):
   d[k].update(brier=avg((a-np.clip(b,0,1))**2,w),auc=base.auc(a,b,w))
 if y.shape[1]==2:
  d['feature_vs_error']={f:base.corr(x[:,i],y[:,0],w) for i,f in enumerate(features)}
  d['risk_coverage']={}
  for n,j in (('expected_error',0),('failure_score',1)):
   ix=np.argsort(p[:,j],kind='stable');c=np.cumsum(w[ix]);rr=[]
   for fraction in (.25,.5,.75,1.):
    ii=ix[:max(1,np.searchsorted(c,fraction*w.sum())+1)]
    rr.append(dict(target=fraction,coverage=float(w[ii].sum()/w.sum()),wrong=avg(y[ii,1],w[ii]),mae_pp=avg(y[ii,0],w[ii])))
   d['risk_coverage'][n]=rr
  z=np.clip(p[:,1],0,1);d['calibration_bins']=[]
  for lo,hi in zip((0,.2,.4,.6,.8),(.2,.4,.6,.8,1.0000001)):
   ii=(z>=lo)&(z<hi);d['calibration_bins'].append(dict(lo=lo,hi=min(1.,hi),n=int(ii.sum()),weight=float(w[ii].sum()),mean_score=avg(z[ii],w[ii]),actual_failure=avg(y[ii,1],w[ii])))
 return d
def main(out):
 start=time.perf_counter();source=read(R/'data/cache/view_predictions.json',H);cache=read(R/'data/cache/uncertainty_features.json',F);old=read(R/'results/reliability/diagnostic_rows.json',D);support=read(R/'data/cache/training_support.json',SUP);provenance=read(R/'data/cache/prototype_provenance.json',PROT)
 assert cache['parity_pass'] and cache['encoder']['enabled'] and cache['parity_max_pixel_delta']==0 and len(cache['rows'])==870
 rows=source['rows'];ss=sorted({r['group']['sample'] for r in rows});assert len(rows)==133 and len(ss)==3
 fmap={(r['group_id'],r['scope'],r['view'],r['tag']):r['features'] for r in cache['rows']};assert len(fmap)==870
 assert len(support['rows'])==870 and support['prototype_sha256']==PROT and support['source_sha256']==H
 refs={(p['view'],p['scope'],p['tag']):p for p in provenance['references']};assert len(refs)==24
 for (v,sc,t),p in refs.items():
  expected=source['fits'][v]['dino_'+sc+'|'+t]
  assert p['train_states']==expected['train_samples'] and p['train_ids']==expected['train_ids']
  assert len(p['train_rois'])==4*len(p['train_states'])
 for r in support['rows']:
  k=(r['group_id'],r['scope'],r['view'],r['tag']);assert k in fmap
  allowed=refs[r['view'],r['scope'],r['tag']]['train_states']
  assert r['source_states']==allowed and r['held'] not in allowed and r['image_id'] not in refs[r['view'],r['scope'],r['tag']]['train_ids']
  assert set(r['features'])==set(SUPPORT) and np.isfinite(list(r['features'].values())).all()
  fmap[k]=dict(fmap[k],**r['features'])
 oldmap={(r['scope'],r['id'],r['subset'],r['action'],r['method']):r['p'] for r in old}
 pred={};diag=[];models=[];fold_audit=[];parity=0;maxdelta=0.
 def feature(r,tag,s,scope,method):
  x=base.obs(r,tag,s,scope);names=METHODS[method]
  if not names:return x
  new=np.mean([[fmap[(r['group_id'],scope,v,tag)][n] for n in names] for v in s],axis=0)
  return np.r_[x,new]
 for scope in ('official','extended'):
  population=[r for r in rows if scope=='extended' or r['official']]
  for held in ss:
   tr=[r for r in population if r['group']['sample']!=held];te=[r for r in population if r['group']['sample']==held];others=[s for s in ss if s!=held]
   assert not {r['group']['mask_identity'] for r in tr}&{r['group']['mask_identity'] for r in te}
   tags=['single_'+next(s for s in others if s!=r['group']['sample']) for r in tr];tag='outer_'+held;w=weighted_rows(tr);tw=weighted_rows(te)
   for v in PAIR:
    for a in ('rank','dino'):
     for r,t in zip(tr,tags):
      fitobj=source['fits'][v][a+'_'+scope+'|'+t];assert fitobj['train_samples']==[t[7:]] and held not in fitobj['train_samples'] and r['views'][v]['id'] not in fitobj['train_ids']
     assert source['fits'][v][a+'_'+scope+'|'+tag]['train_samples']==others
   for method,names in METHODS.items():
    for s in SUB:
     x=np.array([feature(r,t,s,scope,method) for r,t in zip(tr,tags)])
     for action in (None,ACTION) if s==LOW else (None,):
      y=np.array([base.labels(r,t,s,scope,action) for r,t in zip(tr,tags)])
      fit=base.fit(x,y,w);models.append(dict(scope=scope,held=held,method=method,subset=key(s),action=action,features=base.FEATURES+names,parameters=[v.tolist() for v in fit]))
      for r,ww in zip(te,tw):
       # Redact all label-bearing fields and unused view predictions; then re-evaluate the feature path.
       stripped={'group_id':r['group_id'],'views':{}}
       for v in s:
        q=r['views'][v];pp=q['predictions'][tag];stripped['views'][v]={'diagnostics':q['diagnostics'],'predictions':{tag:{k:{a:b for a,b in p.items() if a not in ('dice','iou')} for k,p in pp.items()}}}
       xx=feature(stripped,tag,s,scope,method);assert np.array_equal(xx,feature(r,tag,s,scope,method))
       pp=base.predict(fit,xx,'prior' if method=='prior' else 'ridge');i=r['group_id']
       if method in ('prior','base','spatial'):
        oldp=oldmap[scope,i,key(s),action,method];delta=float(np.max(abs(pp-oldp)));maxdelta=max(maxdelta,delta);assert delta<2e-8;parity+=1
       pred[scope,i,s,action,method]=pp
       diag.append(dict(scope=scope,held=held,official=r['official'],id=i,subset=key(s),action=action,method=method,w=float(ww),x=xx.tolist(),y=base.labels(r,tag,s,scope,action),p=pp.tolist()))
   fold_audit.append(dict(scope=scope,held=held,train=len(tr),test=len(te),train_states=others,train_roi=len(set(r['group']['mask_identity'] for r in tr)),test_roi=len(set(r['group']['mask_identity'] for r in te))))
 # Diagnostics are evaluated separately for each held specimen and pooled ROI-balanced.
 dg=collections.defaultdict(list)
 for r in diag:
  dg[(r['scope'],r['held'],r['subset'],r['action'],r['method'])].append(r);dg[(r['scope'],'ALL',r['subset'],r['action'],r['method'])].append(r)
 diagnostics=[dict(scope=k[0],held=k[1],subset=k[2],action=k[3],method=k[4],n=len(rr),metrics=diagnostic(rr,base.FEATURES+METHODS[k[4]])) for k,rr in dg.items()]
 byid={r['group_id']:r for r in rows};meta={i:dict(held=r['group']['sample'],roi=r['group']['mask_identity'],official=r['official'],cost={v:r['views'][v]['dwell']*math.prod(r['views'][v]['shape'])*1e6 for v in PAIR}) for i,r in byid.items()}
 errors={(scope,i,s):float(base.error(r,'outer_'+meta[i]['held'],s,scope)) if hasattr(base,'error') else 100*abs(base.obs(r,'outer_'+meta[i]['held'],s,scope)[0]-r['truth']) for scope in ('official','extended') for i,r in byid.items() for s in SUB}
 reports=[];traces=[]
 def score(scope,i,s,method,gate):
  q=pred[scope,i,s,None,method];return float(max(0,q[0])) if gate=='error' else float(np.clip(q[1],0,1))
 def evaluate_report(scope,pop,method,policy,lam,gate,cutoff):
  counts=collections.Counter(meta[i]['roi'] for i in pop)
  def evaluate(i,acq,accept):
   m=meta[i];c=m['cost'];s=PAIR if acq else LOW
   return dict(id=i,held=m['held'],roi=m['roi'],w=1/counts[m['roi']],acquired=bool(acq),accepted=bool(accept),error_pp=errors[scope,i,s],initial_error_pp=errors[scope,i,LOW],relative_cost=sum(c[v] for v in s)/c[LOW[0]],pixel_microseconds=sum(c[v] for v in s))
  decisions={};details={}
  for i in pop:
   c=meta[i]['cost'];ratio=c[ACTION]/c[LOW[0]];initial=score(scope,i,LOW,method,gate);benefit=float(pred[scope,i,LOW,ACTION,method][2]);net=benefit-lam*ratio
   acq=bool(policy!='low_only' and net>0 and (policy!='need_based' or cutoff is None or initial>cutoff))
   s=PAIR if acq else LOW;final=score(scope,i,s,method,gate);accept=bool(cutoff is None or final<=cutoff)
   decisions[i]=(acq,accept);details[i]=dict(initial_score=initial,predicted_gain_pp=benefit,cost_penalty_pp=lam*ratio,net_gain_pp=net,final_score=final)
  rr=[evaluate(i,*decisions[i]) for i in pop];m=metrics(rr)
  # Official: one record per physical ROI, exact matching within state/official status/cost.
  # Extended: strict within-ROI matching preserves both pooled and ROI-balanced cost and coverage.
  strata=collections.defaultdict(list)
  for i in pop:
   q=meta[i];k=(q['held'],q['official'],tuple(q['cost'].values()),q['roi'] if scope=='extended' and len(pop)>12 else None);strata[k].append(i)
  sims=[];low=[]
  for ii in strata.values():
   k=sum(decisions[i][1] for i in ii);rank=sorted(ii,key=lambda i:(score(scope,i,LOW,method,gate),i));acc=set(rank[:k])
   for i in ii:low.append(evaluate(i,False,i in acc))
  for seed in range(100):
   rng=np.random.default_rng(seed);sim=[]
   for ii in strata.values():
    k=sum(decisions[i][1] for i in ii);perm=list(rng.permutation(ii));acq={i:decisions[src][0] for i,src in zip(ii,perm)}
    rank=sorted(ii,key=lambda i:(score(scope,i,PAIR if acq[i] else LOW,method,gate),i));acc=set(rank[:k])
    for i in ii:sim.append(evaluate(i,acq[i],i in acc))
   z=metrics(sim)
   for typ in ('pooled','roi_macro'):
    for k in ('relative_cost','pixel_microseconds','coverage'):assert math.isclose(z[typ][k],m[typ][k],abs_tol=1e-9,rel_tol=1e-12)
   sims.append(z)
  def dist(typ,k):
   ar=[z[typ][k] for z in sims if z[typ][k] is not None];return dict(mean=float(np.mean(ar)),q05=float(np.quantile(ar,.05)),q95=float(np.quantile(ar,.95))) if ar else None
  report=dict(scope=scope,population='official' if all(meta[i]['official'] for i in pop) else 'all',method=method,policy=policy,lam=lam,gate=gate,cutoff=cutoff,metrics=m,per_state={h:metrics([r for r in rr if r['held']==h]) for h in ss},random_acquisition_model_gate={typ:{k:dist(typ,k) for k in ('all_mae_pp','accepted_mae_pp','wrong_accepted','wrong_all','coverage','relative_cost')} for typ in ('pooled','roi_macro')},low_only_matched_coverage=metrics(low),nontrivial_acquisition_strata=sum(len({decisions[i][0] for i in ii})>1 for ii in strata.values()))
  reports.append(report);traces.append(dict(**{k:report[k] for k in ('scope','population','method','policy','lam','gate','cutoff')},rows=[dict(r,**details[r['id']]) for r in rr]))
 for scope in ('official','extended'):
  for pop in ([i for i in byid if meta[i]['official']],list(byid)) if scope=='extended' else ([i for i in byid if meta[i]['official']],):
   for method in METHODS:
    # Gate-only comparison, primary expected-error 5 pp and probability-like failure score .2;
    # all-accepted acquisition and acceptance sensitivity at two fixed error cutoffs.
    for gate,cut in [('error',5.),('error',7.5),('failure',.2),('failure',.4)]:
     evaluate_report(scope,pop,method,'low_only',1.,gate,cut)
     evaluate_report(scope,pop,method,'gain_first',1.,gate,cut)
     evaluate_report(scope,pop,method,'need_based',1.,gate,cut)
    for lam in (.25,1.,2.):
     evaluate_report(scope,pop,method,'gain_first',lam,'error',None)
   print('completed',scope,len(pop),'reports',len(reports),flush=True)
 atomic(out/'summary.json',dict(input_hash=H,feature_hash=F,baseline_diagnostic_hash=D,support_hash=SUP,prototype_hash=PROT,features=METHODS,fold_audit=fold_audit,baseline_parity_count=parity,baseline_max_delta=maxdelta,diagnostics=diagnostics,policies=reports,elapsed_seconds=time.perf_counter()-start,protocol='Fixed ridge alpha 4; prior/base/spatial/support-global/support-prototype/support-all/spatial-support; all models use same frozen hybrid fraction estimate; no held-state labels or unobserved values as decision features. Two cheap views only. Fixed gate thresholds and cost penalties before this outcome evaluation; prior outer exposure disclosed.'))
 atomic(out/'diagnostic_rows.json',diag);atomic(out/'models.json',models);atomic(out/'traces.json',traces)
 print('complete',len(diag),'diagnostic records',len(reports),'policies',parity,'baseline parity max',maxdelta,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
