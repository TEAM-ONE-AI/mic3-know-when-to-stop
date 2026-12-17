"""Follow-up to predeclared direct-benefit v1. No model refits; reuse saved held-out predictions."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import json, hashlib, sys, collections, math
from pathlib import Path
import numpy as np
V=('BSE_low','BSE_high','SE_low','SE_high')
LOW=(V[0],)
HASH='257e69bf5185cd203995100e414891ce81f707c1fe43d5567ebd1fa406f5c079'
DIAG='50d7ec4087dfab8b270492b89f0916a29e1121c805528a36e6ca27892ed6d24f'
def read(p,h):
 b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==h;return json.loads(b)
def atomic(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def key(s):return '+'.join(s)
def eval_est(r,scope,s):
 tag='outer_'+r['group']['sample']
 return float(np.mean([r['views'][v]['predictions'][tag][a+'_'+scope]['fractions'][10] for v in s for a in ('rank','dino')]))
def metric(rr):
 w=np.array([r['w'] for r in rr]);e=np.array([r['error_pp'] for r in rr]);e0=np.array([r['initial_error_pp'] for r in rr]);a=np.array([r['accepted'] for r in rr],bool);wrong=e>5+1e-10;bad=e0>5+1e-10;cost=np.array([r['relative_cost'] for r in rr]);raw=np.array([r['pixel_microseconds'] for r in rr]);up=np.array([len(r['views'])>1 for r in rr]);gain=e0-e
 def avg(x,wt):return float(np.average(x,weights=wt)) if len(x) and wt.sum()>0 else None
 def stats(w):return dict(all_mae_pp=avg(e,w),accepted_mae_pp=avg(e[a],w[a]),mean_gain_pp=avg(gain,w),coverage=avg(a,w),wrong_accepted=avg(wrong[a],w[a]),wrong_all=avg(wrong&a,w),relative_cost=avg(cost,w),pixel_microseconds=avg(raw,w))
 return dict(n=len(rr),accepted=int(a.sum()),wrong=int((wrong&a).sum()),upgraded=int(up.sum()),rescues=int((bad&~wrong&a&up).sum()),harms=int((~bad&wrong&a&up).sum()),improved=int((up&(gain>1e-10)).sum()),worsened=int((up&(gain< -1e-10)).sum()),pooled=stats(np.ones(len(rr))),roi_macro=stats(w))
def main(src,diag,out):
 data=read(src,HASH);diagnostic=read(diag,DIAG);rows=data['rows'];byid={r['group_id']:r for r in rows};assert len(byid)==133
 # Deliberately discard labels, targets and truth from all decision inputs.
 pred={(r['scope'],r['id'],r['subset'],r['action'],r['method']):(r['p'],r['x']) for r in diagnostic}
 assert len(pred)==len(diagnostic)==5800
 metadata={r['group_id']:{'held':r['group']['sample'],'roi':r['group']['mask_identity'],'official':r['official'],'costs':{v:r['views'][v]['dwell']*math.prod(r['views'][v]['shape'])*1e6 for v in V}} for r in rows}
 errors={(scope,i,s):100*abs(eval_est(r,scope,s)-r['truth']) for scope in ('official','extended') for i,r in byid.items() for s in [LOW,*[(V[0],v) for v in V[1:]]]}
 reports=[]; traces=[]; seeds=range(100)
 def run_report(scope,pop,method,decision,report_name,selection_meta):
    ids=sorted(pop);cnt=collections.Counter(metadata[i]['roi'] for i in ids)
    def evalrow(i,s,accept):
        m=metadata[i];c=m['costs'];return dict(id=i,held=m['held'],roi=m['roi'],w=1/cnt[m['roi']],views=list(s),accepted=bool(accept),error_pp=errors[scope,i,s],initial_error_pp=errors[scope,i,LOW],relative_cost=sum(c[v] for v in s)/c[V[0]],pixel_microseconds=sum(c[v] for v in s))
    rr=[evalrow(i,*decision[i]) for i in ids];base=metric(rr)
    strata=collections.defaultdict(list)
    for i in ids:
        m=metadata[i];strata[(m['held'],m['official'],tuple(m['costs'].values()))].append(i)
    sims=[]
    for seed in seeds:
        rng=np.random.default_rng(seed);q=[]
        for ii in strata.values():
            for dst,source in zip(ii,rng.permutation(ii)):q.append(evalrow(dst,*decision[source]))
        m=metric(q);assert abs(m['pooled']['relative_cost']-base['pooled']['relative_cost'])<1e-9 and math.isclose(m['pooled']['pixel_microseconds'],base['pooled']['pixel_microseconds'],rel_tol=1e-12) and m['accepted']==base['accepted'];sims.append(m)
    def dist(pop,k):
        ar=[m[pop][k] for m in sims if m[pop][k] is not None];return dict(mean=float(np.mean(ar)),q05=float(np.quantile(ar,.05)),q95=float(np.quantile(ar,.95))) if ar else None
    reports.append(dict(scope=scope,population=report_name,method=method,selection=selection_meta,metrics=base,per_state={h:metric([r for r in rr if r['held']==h]) for h in sorted({r['held'] for r in rr})},random=dict(draws=len(sims),nontrivial_strata=sum(len({decision[i] for i in ii})>1 for ii in strata.values()),**{p:{k:dist(p,k) for k in ('all_mae_pp','accepted_mae_pp','mean_gain_pp','wrong_accepted','wrong_all','coverage','relative_cost')} for p in ('pooled','roi_macro')})))
    traces.append(dict(scope=scope,population=report_name,method=method,selection=selection_meta,rows=rr))
 for scope in ('official','extended'):
    for official_only in ((True,) if scope=='official' else (False,True)):
      pop=[i for i in byid if not official_only or metadata[i]['official']];name='official' if official_only else 'all'
      # Fixed no-acquisition and fixed paired-view controls.
      for s in [LOW,*[(V[0],v) for v in V[1:]]]:
        run_report(scope,pop,'fixed',{i:(s,True) for i in pop},name,{'view':key(s)})
      # Fixed per-action, cost-stratified batch budget. Same selected count and costs per stratum
      # across direct gain, current predicted error, disagreement heuristic and random comparator.
      for a in V[1:]:
        strata=collections.defaultdict(list)
        for i in pop:
            m=metadata[i];strata[(m['held'],m['official'],tuple(m['costs'].values()))].append(i)
        for frac in (.25,.5,.75):
          for method in ('direct_gain','current_error','disagreement'):
            decision={i:(LOW,True) for i in pop};k_total=0;movable=0
            for ii in strata.values():
                k=min(len(ii),int(math.floor(frac*len(ii)+.5)));k_total+=k;movable+=len(ii) if 0<k<len(ii) else 0
                def score(i):
                    p,x=pred[scope,i,key(LOW),a,'ridge']
                    return p[2] if method=='direct_gain' else p[0] if method=='current_error' else x[2]
                for i in sorted(ii,key=lambda i:(-score(i),i))[:k]:decision[i]=((V[0],a),True)
            run_report(scope,pop,'batch_'+method,decision,name,dict(action=a,target_fraction=frac,upgraded=k_total,movable_groups=movable))
      # One-frame acquisition decision driven by expected continuous improvement, not binary crossing.
      # All accepted is the primary acquisition-only test; post-acquisition error-based abstention
      # thresholds are secondary and not claimed calibrated probabilities.
      for method in ('prior','ridge'):
        for lam in (.25,1.,2.):
          for cutoff in (None,5.,7.5):
            decision={}
            for i in pop:
                c=metadata[i]['costs']; choices=[(0.,0,None)]
                for a in V[1:]:
                    p,_=pred[scope,i,key(LOW),a,method];choices.append((float(p[2])-lam*c[a]/c[V[0]],-V.index(a),a))
                a=max(choices)[2];s=LOW if a is None else (V[0],a)
                p,_=pred[scope,i,key(s),None,method]
                decision[i]=(s, cutoff is None or max(0,p[0])<=cutoff)
            run_report(scope,pop,'frame_'+method,decision,name,dict(cost_penalty_pp_per_initial_cost=lam,accept_predicted_error_pp_le=cutoff))
      print(scope,name,'done',flush=True)
 atomic(out/'summary.json',dict(input_hash=HASH,diagnostic_hash=DIAG,protocol='Exploratory follow-up selected after observing continuous benefit association in direct-benefit v1, no refit; fixed comparisons and thresholds. Batch is not sequential; frame policy uses one possible upgrade, and acceptance only after observing selected subset. Raw proxy pixel-microseconds.',reports=reports))
 atomic(out/'traces.json',traces)
 print('Complete',len(reports),'reports',flush=True)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
