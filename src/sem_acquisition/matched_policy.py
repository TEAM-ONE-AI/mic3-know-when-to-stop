"""Matched acquisition replay using frozen cross-fitted predictions; no new image processing.
Policy inputs contain only observed-view estimates and diagnostics. All policies start BSE_low.
Inner source/target exclude outer test specimen; fixed .5 for every measurement fit.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='4'
import json, hashlib, collections, itertools, time, math, argparse
from pathlib import Path
import numpy as np
from .paths import ROOT as R
V=('BSE_low','BSE_high','SE_low','SE_high')
SUB=[tuple(v for i,v in enumerate(V) if n&(1<<i)) for n in range(1,16,2)]
KEY=lambda s:'+'.join(s)
CONFIG=[(a,b) for a in ('rank','dino','hybrid') for b in ('official','extended')]
# Fixed exploratory operating points, not chosen on outer labels.
POINTS=[(.35,.03),(.5,.03),(.65,.03),(.5,.01),(.5,.10)]
def atomic(p,x):
 p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def cost(r,s):return sum(r['views'][v]['dwell']*math.prod(r['views'][v]['shape']) for v in s)
def state(r,tag,s,arch,scope):
 vals=[]; feats=[]
 for v in s:
  q=r['views'][v]; pp=q['predictions'][tag]; ps=[pp[a+'_'+scope] for a in (('rank','dino') if arch=='hybrid' else (arch,))]
  f=[p['fractions'][10] for p in ps]; vals.append(float(np.mean(f)))
  for p in ps:feats.extend([p['fractions'][10],p['soft_fraction'],p['ambiguity'],p['near_half'],p['fractions'][6]-p['fractions'][14]])
  if arch=='hybrid':feats.extend(pp['disagreement_'+scope].values())
  feats.extend(q['diagnostics']);feats.append(math.log(max(q['dwell'],1e-12)))
 return float(np.mean(vals)), np.array(feats+[float(np.mean(vals)),float(np.std(vals)),float(np.ptp(vals))])
def neighbors(train,test,x,y):
 # Region-balanced local regression. Scale from inner cross-fits only.
 sd=np.maximum(x.std(0),.005); d=np.sqrt(np.mean(np.minimum(abs((x[None,:,:]-y[:,None,:])/sd),8)**2,axis=2));ids=np.array([r['group']['mask_identity'] for r in train]);w=np.zeros_like(d)
 for i,r in enumerate(test):
  g=r['group']
  for j,t in enumerate(train):
   h=t['group'];d[i,j]+=.45*(g['microscope']!=h['microscope'])+.25*(g['voltage']!=h['voltage'])+.25*(g['etching']!=h['etching'])+.25*min(abs(math.log2(g['magnification']/h['magnification'])),3)
  for k in sorted(set(ids)):
   ix=np.flatnonzero(ids==k);ix=ix[np.argsort(d[i,ix],kind='stable')[:3]];w[i,ix]=np.exp(-d[i,ix].mean())/len(ix)
 return w/np.maximum(w.sum(1,keepdims=True),1e-12)
def evalrow(r,s,est,risk,accepted=True):
 err=100*abs(est-r['truth']); c=cost(r,s)
 return dict(group_id=r['group_id'],sample=r['group']['sample'],mask_identity=r['group']['mask_identity'],official=r['official'],acquired=KEY(s),accepted=bool(accepted),prediction=est,truth=r['truth'],error_pp=err,wrong=err>5+1e-10,relative_cost=c/cost(r,(V[0],)),pixel_dwell_cost=c,risk=risk)
def metric(rr):
 a=[r for r in rr if r['accepted']]; cnt=collections.Counter(r['mask_identity'] for r in rr)
 def mean(k,z,weighted=False):
  if not z:return None
  return float(np.average([r[k] for r in z],weights=[1/cnt[r['mask_identity']] for r in z] if weighted else None))
 return dict(n=len(rr),accepted=len(a),coverage=len(a)/len(rr),wrong_stops=sum(r['wrong'] for r in a),wrong_stop_rate=mean('wrong',a),accepted_mae_pp=mean('error_pp',a),all_mae_pp=mean('error_pp',rr),relative_cost=mean('relative_cost',rr),pixel_dwell_cost=mean('pixel_dwell_cost',rr),roi_coverage=mean('accepted',rr,True),roi_wrong_stop=mean('wrong',a,True),roi_accepted_mae=mean('error_pp',a,True),n_extra=sum('+' in r['acquired'] for r in rr),n_multi=sum(r['acquired'].count('+')>=2 for r in rr))
def random_match(rr,avail):
 strata=collections.defaultdict(list)
 for i,r in enumerate(rr):
  a=avail[r['group_id']];vec=tuple((round(a[KEY(s)]['relative_cost'],9),round(a[KEY(s)]['pixel_dwell_cost'],9)) for s in SUB);strata[(r['sample'],r['official'],vec)].append(i)
 rng=np.random.default_rng(20261217);ms=[];target=metric(rr)
 for _ in range(100):
  q=[None]*len(rr)
  for ii in strata.values():
   for dst,src in zip(ii,rng.permutation(ii)):
    r=rr[src];q[dst]=dict(avail[rr[dst]['group_id']][r['acquired']],accepted=r['accepted'])
  m=metric(q);assert abs(m['relative_cost']-target['relative_cost'])<1e-8 and abs(m['pixel_dwell_cost']-target['pixel_dwell_cost'])<1e-8;ms.append(m)
 return dict(draws=len(ms),nontrivial_strata=sum(len({(rr[i]['acquired'],rr[i]['accepted']) for i in ii})>1 for ii in strata.values()),**{k:float(np.mean([m[k] for m in ms])) if ms[0][k] is not None else None for k in ('wrong_stop_rate','accepted_mae_pp')})
def run(source,output):
 start=time.perf_counter();raw=source.read_bytes();assert hashlib.sha256(raw).hexdigest()=='257e69bf5185cd203995100e414891ce81f707c1fe43d5567ebd1fa406f5c079', 'Unexpected all-view evidence';data=json.loads(raw);rows=data['rows'];ss=sorted({r['group']['sample'] for r in rows});assert len(rows)==133 and len(ss)==3 and sum(r['official'] for r in rows)==12
 assert data['low_bse_parity']['n']==1064 and not data['low_bse_parity']['violations']
 result=dict(source_sha256=hashlib.sha256(raw).hexdigest(),protocol='Exploratory fixed-threshold matched rank/DINO/hybrid fraction averaging; outer two-state measurement model, inner single-state crossfits; region-balanced local failure risk with shrinkage. Outer/inner fit-size shift limits calibration. Current subset only for predicted current and next risk, metadata known beforehand. Cost-matched random final actions; no claim independent confirmation.',points=POINTS,summary=[],policies={},folds=[])
 for arch,scope in CONFIG:
  name=arch+'_'+scope;avail={};future={}
  for held in ss:
   tr=[r for r in rows if r['group']['sample']!=held];te=[r for r in rows if r['group']['sample']==held];others=[s for s in ss if s!=held];assert not {r['group']['mask_identity'] for r in tr}&{r['group']['mask_identity'] for r in te}
   tags=['single_'+next(s for s in others if s!=r['group']['sample']) for r in tr];tag='outer_'+held
   for v in V:
    for a in ('rank','dino'):
     for t,r in zip(tags,tr):assert data['fits'][v][a+'_'+scope+'|'+t]['train_samples']==[t[7:]] and held not in data['fits'][v][a+'_'+scope+'|'+t]['train_samples']
     assert data['fits'][v][a+'_'+scope+'|'+tag]['train_samples']==others
   train={s:[state(r,t,s,arch,scope) for r,t in zip(tr,tags)] for s in SUB};test={s:[state(r,tag,s,arch,scope) for r in te] for s in SUB}
   errors={s:np.array([abs(p[0]-r['truth'])>.05+1e-12 for p,r in zip(train[s],tr)],float) for s in SUB}
   # Training risk targets may use additional views; test risk inputs never do.
   for i,r in enumerate(te):avail[r['group_id']]={};future[r['group_id']]={}
   for s in SUB:
    w=neighbors(tr,te,np.array([p[1] for p in train[s]]),np.array([p[1] for p in test[s]])); risks=(.5+4*(w@errors[s]))/5
    nxt={t:(.5+4*(w@errors[t]))/5 for t in SUB if len(t)==len(s)+1 and set(s)<set(t)}
    for i,r in enumerate(te):
     avail[r['group_id']][KEY(s)]=evalrow(r,s,test[s][i][0],float(risks[i]));future[r['group_id']][KEY(s)]={KEY(t):float(z[i]) for t,z in nxt.items()}
   result['folds'].append(dict(model=name,held=held,train_states=others,train_groups=len(tr),test_groups=len(te)))
  pol={ 'fixed_'+KEY(s):[avail[r['group_id']][KEY(s)] for r in rows] for s in SUB}
  for penalty,lam in POINTS:
   for limit in (1,4):
    rr=[]
    for r in rows:
     a=avail[r['group_id']];f=future[r['group_id']];s=(V[0],);trace=[]
     while True:
      k=KEY(s);q=a[k];acts=[(q['risk'],0,'accept'),(penalty,1,'abstain')]
      if len(s)<limit:
       for t,z in f[k].items():
        add=next(v for v in t.split('+') if v not in s);acts.append((z+lam*cost(r,(add,))/cost(r,(V[0],)),2,t))
      _,_,action=min(acts);trace.append(dict(observed=k,action=action,risk=q['risk'],next_risks=f[k] if len(s)<limit else {}))
      if action in ('accept','abstain'):rr.append(dict(q,accepted=action=='accept',trace=trace));break
      s=tuple(action.split('+'))
    pol[f'limit{limit}_a{penalty:g}_c{lam:g}']=rr
  for method,rr in pol.items():
   result['policies'][name+'|'+method]=rr
   for sc in ('official','all'):
    q=[r for r in rr if sc=='all' or r['official']];m=metric(q);m.update(model=name,method=method,scope=sc)
    if method.startswith('limit'):m['matched_random']=random_match(q,avail)
    result['summary'].append(m)
  atomic(output,result);print('completed',name,round(time.perf_counter()-start,2),flush=True)
 result['elapsed_seconds']=time.perf_counter()-start;atomic(output,result)
 print(json.dumps([m for m in result['summary'] if m['method'] in ('fixed_BSE_low','limit4_a0.5_c0.03')],indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=R/'data/cache/view_predictions.json');p.add_argument('--output',type=Path,default=R/'results/matched_policy/results.json');a=p.parse_args();run(a.source,a.output)
