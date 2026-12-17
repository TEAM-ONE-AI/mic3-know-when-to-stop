"""Audit continuous acquisition allocation with exact within-ROI controls, no refitting."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import json, hashlib, sys, collections, math, csv
from pathlib import Path
import numpy as np
V=('BSE_low','BSE_high','SE_low','SE_high');LOW=(V[0],)
H='257e69bf5185cd203995100e414891ce81f707c1fe43d5567ebd1fa406f5c079'
D='50d7ec4087dfab8b270492b89f0916a29e1121c805528a36e6ca27892ed6d24f'
T='ed89818605d00fc126100ef71b76e8eb6f365aa4ac0fe44a104a7e5248b03924'
S='c45366863ba29b76f6aaa7c7481627ee19a5c0ecfc6d6c304e3b54fa162b36c8'
def read(p,h):
 b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==h;return json.loads(b)
def atomic(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def key(s):return '+'.join(s)
def avg(z,w):
 return float(np.average(z,weights=w)) if len(z) and np.sum(w)>0 else None
def metric(rr):
 w=np.array([r['w'] for r in rr]);e=np.array([r['error_pp'] for r in rr]);e0=np.array([r['initial_error_pp'] for r in rr]);a=np.array([r['accepted'] for r in rr],bool);wrong=e>5+1e-10;bad=e0>5+1e-10;cost=np.array([r['relative_cost'] for r in rr]);raw=np.array([r['pixel_microseconds'] for r in rr]);up=np.array([len(r['views'])>1 for r in rr])
 def stats(w):return dict(all_mae_pp=avg(e,w),accepted_mae_pp=avg(e[a],w[a]),mean_gain_pp=avg(e0-e,w),coverage=avg(a,w),wrong_accepted=avg(wrong[a],w[a]),wrong_all=avg(wrong&a,w),relative_cost=avg(cost,w),pixel_microseconds=avg(raw,w))
 return dict(n=len(rr),accepted=int(a.sum()),wrong=int((wrong&a).sum()),upgraded=int(up.sum()),rescues=int((bad&~wrong&a&up).sum()),harms=int((~bad&wrong&a&up).sum()),improved=int((up&(e<e0-1e-10)).sum()),worsened=int((up&(e>e0+1e-10)).sum()),pooled=stats(np.ones(len(rr))),roi_macro=stats(w))
def main(src,diag,traces,summary,out):
 data=read(src,H);dr=read(diag,D);tt=read(traces,T);s=read(summary,S)
 rows={r['group_id']:r for r in data['rows']};assert len(rows)==133 and len(tt)==len(s['reports'])==147
 p={(r['scope'],r['id'],r['subset'],r['action'],r['method']):(r['p'],r['x']) for r in dr}
 meta={i:dict(held=r['group']['sample'],roi=r['group']['mask_identity'],official=r['official'],cost={v:r['views'][v]['dwell']*math.prod(r['views'][v]['shape'])*1e6 for v in V}) for i,r in rows.items()}
 def estimated(i,scope,s):
    r=rows[i];tag='outer_'+meta[i]['held']
    return np.mean([r['views'][v]['predictions'][tag][a+'_'+scope]['fractions'][10] for v in s for a in ('rank','dino')])
 errors={(scope,i,s):float(100*abs(estimated(i,scope,s)-r['truth'])) for i,r in rows.items() for scope in ('official','extended') for s in [LOW,*[(V[0],a) for a in V[1:]]]}
 def decision(i,scope,method,lam,cutoff):
    c=meta[i]['cost']; a=max([(0.,0,None)]+[(p[scope,i,key(LOW),a,method][0][2]-lam*c[a]/c[V[0]],-V.index(a),a) for a in V[1:]])[2];s=LOW if a is None else (V[0],a)
    accept=cutoff is None or max(0,p[scope,i,key(s),None,method][0][0])<=cutoff
    return s,accept
 def evalrow(i,scope,s,accept,w):
    m=meta[i];c=m['cost'];return dict(id=i,held=m['held'],roi=m['roi'],w=w,views=list(s),accepted=bool(accept),error_pp=errors[scope,i,s],initial_error_pp=errors[scope,i,LOW],relative_cost=sum(c[v] for v in s)/c[V[0]],pixel_microseconds=sum(c[v] for v in s))
 audits=[];cases=[];N=0
 for item in tt:
    if item['method'] not in ('frame_prior','frame_ridge'):continue
    scope=item['scope']; method=item['method'].split('_')[1];lam=item['selection']['cost_penalty_pp_per_initial_cost'];cut=item['selection']['accept_predicted_error_pp_le'];rr=item['rows']; byid={r['id']:r for r in rr}
    act={i:decision(i,scope,method,lam,cut) for i in byid}
    for i,r in byid.items():
        ss,aa=act[i];assert tuple(r['views'])==ss and r['accepted']==aa
        chk=evalrow(i,scope,ss,aa,r['w'])
        for k in ('error_pp','initial_error_pp','relative_cost','pixel_microseconds'):assert math.isclose(r[k],chk[k],abs_tol=1e-9,rel_tol=1e-12)
        N+=1
    if method!='ridge':continue
    base=metric(rr); strata=collections.defaultdict(list)
    for i in sorted(byid):
        m=meta[i];strata[(m['held'],m['roi'],m['official'],tuple(m['cost'].values()))].append(i)
    def evaluate(dec):return [evalrow(i,scope,*dec[i],byid[i]['w']) for i in sorted(byid)]
    def equal_budget(m):
        for pop in ('pooled','roi_macro'):
            for k in ('relative_cost','pixel_microseconds','coverage'):assert math.isclose(m[pop][k],base[pop][k],abs_tol=1e-9,rel_tol=1e-12),(pop,k,m[pop][k],base[pop][k])
    sims={k:[] for k in ('joint_permutation','random_acquisition_model_gate','fixed_acquisition_random_gate')}
    state_sims=collections.defaultdict(list)
    for seed in range(100):
        rng=np.random.default_rng(seed);maps={k:{} for k in sims}
        for ii in strata.values():
            k=sum(act[i][1] for i in ii); perm=list(rng.permutation(ii))
            for dst,source in zip(ii,perm):maps['joint_permutation'][dst]=act[source]
            # Keep assigned view multiset but select accepted cases using only each observed subset's risk.
            rank=sorted(ii,key=lambda i:(p[scope,i,key(maps['joint_permutation'][i][0]),None,'ridge'][0][0],i))
            selected=set(rank[:k])
            for i in ii:maps['random_acquisition_model_gate'][i]=(maps['joint_permutation'][i][0],i in selected)
            chosen=set(rng.permutation(ii)[:k])
            for i in ii:maps['fixed_acquisition_random_gate'][i]=(act[i][0],i in chosen)
        for label,dec in maps.items():
            rr2=evaluate(dec);m=metric(rr2);equal_budget(m);sims[label].append(m)
            for h in sorted({r['held'] for r in rr2}):state_sims[label,h].append(metric([r for r in rr2 if r['held']==h]))
    # No extra acquisition, rank observed-only current error to match accepted counts per ROI/cost stratum.
    low={}
    for ii in strata.values():
        k=sum(act[i][1] for i in ii);rank=sorted(ii,key=lambda i:(p[scope,i,key(LOW),None,'ridge'][0][0],i));chosen=set(rank[:k])
        for i in ii:low[i]=(LOW,i in chosen)
    lowm=metric(evaluate(low));assert math.isclose(lowm['roi_macro']['coverage'],base['roi_macro']['coverage'],abs_tol=1e-12)
    def dist(ms):
        ans={}
        for pop in ('pooled','roi_macro'):
            ans[pop]={}
            for k in ('all_mae_pp','accepted_mae_pp','wrong_accepted','wrong_all','relative_cost','coverage'):
                ar=[m[pop][k] for m in ms if m[pop][k] is not None];ans[pop][k]=dict(mean=float(np.mean(ar)),q05=float(np.quantile(ar,.05)),q95=float(np.quantile(ar,.95))) if ar else None
        return ans
    audits.append(dict(scope=scope,population=item['population'],lam=lam,cutoff=cut,metrics=base,per_state={h:metric([r for r in rr if r['held']==h]) for h in sorted({r['held'] for r in rr})},strict_controls={k:dist(v) for k,v in sims.items()},strict_per_state={k:{h:dist(state_sims[k,h]) for h in sorted({r['held'] for r in rr})} for k in sims},low_only_matched_coverage=lowm,nontrivial_roi_cost_strata=sum(len({act[i] for i in ii})>1 for ii in strata.values()),nontrivial_acquisition_strata=sum(len({act[i][0] for i in ii})>1 for ii in strata.values())))
    if scope=='extended' and item['population']=='all' and cut is None and lam==1:
        for i,r in byid.items():
            if len(r['views'])==2:
                ss=tuple(r['views']);a=ss[-1];estimate=float(estimated(i,scope,ss));initial=float(estimated(i,scope,LOW));pred=p[scope,i,key(LOW),a,'ridge'][0]
                cases.append(dict(group_id=i,specimen=r['held'],mask_identity=r['roi'],official=meta[i]['official'],action=a,initial_estimate=initial,final_estimate=estimate,reference_fraction=rows[i]['truth'],predicted_gain_pp=pred[2],actual_gain_pp=r['initial_error_pp']-r['error_pp'],initial_error_pp=r['initial_error_pp'],final_error_pp=r['error_pp'],rescued=r['initial_error_pp']>5+1e-10 and r['error_pp']<=5+1e-10,harmed=r['initial_error_pp']<=5+1e-10 and r['error_pp']>5+1e-10,relative_cost=r['relative_cost']))
 assert len(cases)==36 and len(audits)==27
 with (out/'actual_cases.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(cases)
 atomic(out/'audit.json',dict(inputs={'all_views':H,'diagnostics':D,'traces':T,'summary':S},decisions_reproduced=N,policy_audits=audits,cases=cases,protocol='Post-hoc robustness audit of all ridge frame cost penalties and accept cutoffs, no additional model fitting. Strict random strata preserve both pooled and ROI-balanced cost and coverage; random-acquisition model gate uses only acquired subset predictions with matched acceptance count. Low-only model gate matches acceptance count but lower cost. 100 random draws describe benchmark variation, not sampling confidence intervals.'))
 print('Reproduced',N,'frame decisions; strict controls',len(audits),'actual cases',len(cases),flush=True)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
