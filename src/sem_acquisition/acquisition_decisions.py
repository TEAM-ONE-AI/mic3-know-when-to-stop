"""Retrospective classification of acquisition choices using frozen true counterfactual outcomes."""
from pathlib import Path
import sys,json,hashlib,math,csv,collections
from .paths import ROOT as R
def read(path,digest):
 b=(R/path).read_bytes();assert hashlib.sha256(b).hexdigest()==digest;return json.loads(b)
def main(out):
 source=read('data/cache/view_predictions.json','257e69bf5185cd203995100e414891ce81f707c1fe43d5567ebd1fa406f5c079')
 traces=read('results/continuous_gain/traces.json','ed89818605d00fc126100ef71b76e8eb6f365aa4ac0fe44a104a7e5248b03924')
 a=next(x for x in traces if x['scope']=='extended' and x['population']=='all' and x['method']=='frame_ridge' and x['selection']['cost_penalty_pp_per_initial_cost']==1 and x['selection']['accept_predicted_error_pp_le'] is None)
 rows={r['group_id']:r for r in source['rows']};assert len(rows)==len(a['rows'])==133
 rec=[]
 for d in a['rows']:
  r=rows[d['id']];tag='outer_'+r['group']['sample'];v='SE_low'
  def est(views):
   vals=[r['views'][view]['predictions'][tag][arch+'_extended']['fractions'][10] for view in views for arch in ('rank','dino')]
   return sum(vals)/len(vals)
  def cost(view):
   q=r['views'][view];return q['dwell']*math.prod(q['shape'])
  e0=100*abs(est(['BSE_low'])-r['truth']);e1=100*abs(est(['BSE_low',v])-r['truth']);gain=e0-e1
  acquired=len(d['views'])>1;assert not acquired or d['views']==['BSE_low','SE_low']
  assert d['accepted'] and abs(e0-d['initial_error_pp'])<1e-8 and abs((e1 if acquired else e0)-d['error_pp'])<1e-8
  ratio=cost(v)/cost('BSE_low')
  alternatives={view:(e0-100*abs(est(['BSE_low',view])-r['truth'])) for view in ('SE_low','BSE_high','SE_high')}
  rec.append(dict(group_id=d['id'],state=r['group']['sample'],roi=r['group']['mask_identity'],weight=d['w'],acquired=acquired,initial_error_pp=e0,counterfactual_SE_low_error_pp=e1,actual_gain_pp=gain,relative_added_cost=ratio,benefit_any_positive=gain>1e-10,benefit_cost_adjusted=gain>ratio+1e-10,benefit_rescue=e0>5+1e-10 and e1<=5+1e-10,any_view_benefit_cost_adjusted=any(g>cost(view)/cost('BSE_low')+1e-10 for view,g in alternatives.items()),actual_gain_high_BSE_pp=alternatives['BSE_high'],actual_gain_high_SE_pp=alternatives['SE_high']))
 assert sum(x['acquired'] for x in rec)==36
 def matrix(rows,criterion):
  cells={'TP_acquire_beneficial':[],'FP_acquire_not_beneficial':[],'FN_skip_beneficial':[],'TN_skip_not_beneficial':[]}
  for r in rows:
   k=('TP_acquire_beneficial' if r[criterion] else 'FP_acquire_not_beneficial') if r['acquired'] else ('FN_skip_beneficial' if r[criterion] else 'TN_skip_not_beneficial')
   cells[k].append(r)
  return {k:dict(n=len(v),roi_weight=sum(r['weight'] for r in v),mean_signed_gain_pp=sum(r['actual_gain_pp'] for r in v)/len(v) if v else None) for k,v in cells.items()}
 criteria=['benefit_any_positive','benefit_cost_adjusted','benefit_rescue','any_view_benefit_cost_adjusted']
 mats={c:matrix(rec,c) for c in criteria};assert mats['benefit_any_positive']['TP_acquire_beneficial']['n']==21 and mats['benefit_any_positive']['FP_acquire_not_beneficial']['n']==15
 out.mkdir(parents=True,exist_ok=True)
 with open(out/'acquisition_decision_cases.csv','w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rec[0]));w.writeheader();w.writerows(rec)
 summary=dict(n=133,acquired=36,not_acquired=97,policy='Frozen extended frame_ridge lambda1 full accept; all 36 selected optional SE_low. Hindsight labels computed after fixed decisions, not implementation input.',definitions={'benefit_any_positive':'Actual error decreases if low SE is added, ignoring cost, threshold >1e-10 pp. No-change is not beneficial.','benefit_cost_adjusted':'Actual SE_low error reduction exceeds lambda1 × extra relative cost (same penalty in policy), no-change and below-cost gain not beneficial.','benefit_rescue':'Initially outside 5 pp and counterfactual SE_low brings it within 5 pp.','any_view_benefit_cost_adjusted':'At least one available alternative view would have positive net cost-adjusted gain, oracle hindsight only; selected views are all SE_low.'},matrices=mats,per_state={s:{c:matrix([r for r in rec if r['state']==s],c) for c in criteria} for s in sorted({r['state'] for r in rec})},ties=sum(abs(r['actual_gain_pp'])<=1e-10 for r in rec),limitation='133 repeated groups, 12 physical ROI identities, 3 states. Counterfactual comparison using recorded registered images and true reference errors, not observable at decision time; exploratory.')
 (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
 print(json.dumps({c:{k:v['n'] for k,v in m.items()} for c,m in mats.items()}),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
