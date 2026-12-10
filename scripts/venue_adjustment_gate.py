"""Paired out-of-time gate for venue coefficient adjustment. Research only.
Reuse immutable 14-arm predictions. No fit, live forecast or real wagers.
"""
import argparse,gzip,json,datetime
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);args=p.parse_args()
source=json.loads((args.source/'report.json').read_text())
families=sorted(n.removesuffix('_national') for n in source['models'] if n.endswith('_national'))
assert len(families)==7
names=[f+s for f in families for s in ('_national','_venue_adjusted')]
assert set(names)==set(source['models'])
# Store compact records rather than the full JSON rows.
by=defaultdict(dict)
with gzip.open(args.source/'race-rows.json.gz','rt') as f:
    for r in map(json.loads,f):
        k=tuple(r['key']);n=r['model'];assert n in names and k not in by[n]
        ex=r['exclusion']['marginal']
        by[n][k]=(int(r['settlement_verified']),float(r['loss']),float(r['trio_loss']),
          int(r['trifecta_hit']),int(r['trio_hit']),int(r['fixed_pair_hit']),int(ex['hit']),
          r['trifecta_paid'] if r['settlement_verified'] else 0,
          r['trio_paid'] if r['settlement_verified'] else 0)
keys=sorted(by[names[0]]);N=len(keys)
assert N==source['common_feature_predicted_n']
assert all(len(by[n])==N and set(by[n])==set(keys) for n in names)
mat=np.array([[by[n][k] for k in keys] for n in names],dtype=float)
del by
assert np.all(mat[:,:,0]==mat[0,:,0])
verified=mat[0,:,0].astype(bool)
days=np.array([datetime.date.fromisoformat(k[0]).toordinal() for k in keys]);venues=np.array([k[1] for k in keys])
months=np.array([k[0][:7] for k in keys]);unique=sorted(set(months));late=months>='2026-10'
# Gains are positive when adjustment helps. All thresholds predeclared.
# Monthly gate uses only previous 90 calendar days; never same-month outcomes.
objectives={'3t_logloss':(1,-1,.005,False),'3f_logloss':(2,-1,.005,False),
            'fixed_pair':(5,1,.005,False),'exclude_pair':(6,1,.005,False),
            '3t_payout':(7,.01,.02,True),'3f_payout':(8,.01,.02,True)}
def metric(a,mask):
    x=a[mask];n=len(x)
    if not n:return {'n':0,'settled_n':0}
    q=x[x[:,0]==1];s=len(q)
    return {'n':n,'settled_n':s,'unsettled_n':n-s,'fixed_pair_pct':100*float(x[:,5].mean()),
       'exclude_pair_pct':100*float(q[:,6].mean()) if s else None,'3t_logloss':float(x[:,1].mean()),'3f_logloss':float(x[:,2].mean()),
       **{m:{'hits':int(q[:,h].sum()),'hit_pct':100*float(q[:,h].mean()) if s else None,
         'stake':100*s,'paid':int(q[:,paid].sum()),'profit':int(q[:,paid].sum())-100*s,
         'roi':float(q[:,paid].mean()) if s else None} for m,h,paid in [('3t',3,7),('3f',4,8)]}}
def summarize(a,choice,base,objective):
    result={'all':metric(a,np.ones(N,bool)),'oct_dec':metric(a,late),
      'monthly':{m:metric(a,months==m) for m in unique},
      'venue':{str(v):metric(a,venues==v) for v in range(1,25)},
      'adjusted_n':int(choice.sum())}
    if objective:
        col,sign,_,settled=objectives[objective];g=(a[:,col]-base[:,col])*sign
        ok=verified if settled else np.ones(N,bool)
        u,ix=np.unique(days[ok],return_inverse=True);ds=np.bincount(ix,weights=g[ok]);dn=np.bincount(ix)
        rng=np.random.default_rng(20261210);samples=[]
        for _ in range(1000):
            i=rng.integers(0,len(u),len(u));samples.append(float(ds[i].sum()/dn[i].sum()))
        result['paired_gain']=float(g[ok].mean())
        result['paired_day_ci95']=list(map(float,np.quantile(samples,[.025,.975])))
    return result
report={'research_only':True,'source_generation':'48453851183-1','source_target_n':source['target_n'],
        'source_predicted_n':N,'source_uncovered_n':source['uncovered_target_n'],
        'settled_n':int(verified.sum()),'unsettled_n':int((~verified).sum()),
        'gate':{'lookback_days':90,'cadence':'monthly','minimum_local':100,'zero_gain_prior_n':200,'objectives':objectives},
        'families':{},'limitations':['Historical fitted models, not untouched prospective data.',
        'All predictions retained; no selection of race coverage. First three months have limited lookback.',
        'Selection uses earlier months only. Payout objectives use verified earlier settlements; no odds used as predictive features.',
        'Fixed thresholds, paired day-cluster intervals are descriptive, unadjusted for multiple testing.',
        'Each objective is an independent research arm; no production change or actual betting.']}
for i,fam in enumerate(families):
    base,adj=mat[i*2],mat[i*2+1]
    out={'national':summarize(base,np.zeros(N,bool),base,None),'venue_adjusted':summarize(adj,np.ones(N,bool),base,None),'gates':{}}
    for name,(col,sign,threshold,settled) in objectives.items():
        diff=(adj[:,col]-base[:,col])*sign;choice=np.zeros(N,bool);decisions=[]
        for m in unique:
            start=datetime.date.fromisoformat(m+'-01').toordinal();prior=(days<start)&(days>=start-90)
            if settled:prior&=verified
            for v in range(1,25):
                tr=prior&(venues==v);n=int(tr.sum());test=(months==m)&(venues==v)
                score=float(diff[tr].sum()/(n+200))
                use=n>=100 and score>threshold
                choice[test]=use
                decisions.append({'month':m,'venue':v,'prior_n':n,'shrunk_gain':score,'adjusted':bool(use),'test_n':int(test.sum())})
        a=np.where(choice[:,None],adj,base);out['gates'][name]=summarize(a,choice,base,name)
        out['gates'][name]['decisions']=decisions
    report['families'][fam]=out
    print(json.dumps({'family':fam,'baseline':out['national']['all'],'gates':{k:{'all':v['all'],'adjusted_n':v['adjusted_n'],'ci':v['paired_day_ci95']} for k,v in out['gates'].items()}},ensure_ascii=False),flush=True)
args.out.mkdir(parents=True,exist_ok=True)
(args.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
