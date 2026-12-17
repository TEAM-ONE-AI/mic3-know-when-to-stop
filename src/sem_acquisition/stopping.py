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
 start=time.perf_counter()
 source=read(R/'data/cache/view_predictions.json',H)
 frozen=read(R/'results/training_support/diagnostic_rows.json','5d36e27934f3504e1cf6560a0844b53ba90358a3b7caafd6b29d42b83d596117')
 rows=source['rows'];ss=sorted({r['group']['sample'] for r in rows});assert len(rows)==133 and len(ss)==3 and len(frozen)==3045
 pred={(r['scope'],r['id'],tuple(r['subset'].split('+')),r['action'],r['method']):np.array(r['p']) for r in frozen}
 assert len(pred)==3045
 # No fit or hyperparameter search. Combine fixed base marginal-gain rule with the newer risk gates.
 for scope,i,s,action,method in list(pred):
  if method in ('spatial','spatial_support'):
   pred[scope,i,s,action,'base_gain_'+method]=pred[scope,i,s,action,'base' if action else method]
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
   for method in ('base_gain_spatial','base_gain_spatial_support'):
    for gate,cut in [('error',5.),('error',7.5),('failure',.2),('failure',.4)]:
     evaluate_report(scope,pop,method,'gain_first',1.,gate,cut)
     evaluate_report(scope,pop,method,'need_based',1.,gate,cut)
   print('completed',scope,len(pop),'reports',len(reports),flush=True)
 # Exact parity of gain-first acquisition decisions against frozen base and final score against the new gate is checked explicitly.
 old=read(R/'results/training_support/summary.json','2cc3f2a5fca37c3c855a769daaf72b9482c05570d2b5afe4bc5142554166be67')
 oldmap={(r['scope'],r['population'],r['method'],r['policy'],r['lam'],r['gate'],r['cutoff']):r for r in old['policies']}
 for r in reports:
  if r['policy']=='gain_first':
   b=oldmap[r['scope'],r['population'],'base','gain_first',1.,r['gate'],r['cutoff']]
   for w in ('pooled','roi_macro'):
    for k in ('all_mae_pp','relative_cost','pixel_microseconds'):assert math.isclose(r['metrics'][w][k],b['metrics'][w][k],rel_tol=1e-12,abs_tol=1e-9)
   assert r['metrics']['upgraded']==b['metrics']['upgraded']
 assert len(reports)==48
 atomic(out/'summary.json',dict(input_hash=H,diagnostic_hash='5d36e27934f3504e1cf6560a0844b53ba90358a3b7caafd6b29d42b83d596117',policies=reports,elapsed_seconds=time.perf_counter()-start,protocol='Post-hoc architectural decoupling experiment: frozen base incremental gain with frozen spatial or spatial+support risk gate. No model fitting, same fixed thresholds and lambda1, same 100 exact-matched random acquisitions and low-only matched acceptance control. No independence or guarantee claim.'))
 atomic(out/'traces.json',traces)
 print('complete',len(reports),'policies',flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
