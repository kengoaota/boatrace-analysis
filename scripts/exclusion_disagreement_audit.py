"""Paired diagnostic on frozen direct-pair research predictions.
No new model fits, collection, odds features or production changes.
Chronological switching is retrospective; all policy settings fixed in advance.
"""
import argparse,gzip,json,datetime
from pathlib import Path
from collections import defaultdict,deque,Counter
import numpy as np
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);args=p.parse_args()
source=json.loads((args.source/'report.json').read_text())
data=defaultdict(dict)
with gzip.open(args.source/'race-rows.json.gz','rt') as f:
    for r in map(json.loads,f):
        k=tuple(r['key']);m=r['model'];assert m not in data[k];data[k][m]=r
base='baseline_A_marginal'
names=sorted(source['models']);assert len(data)==source['common_feature_predicted_n']
for k,rs in data.items():
    assert set(rs)==set(names)
    assert len({tuple(r['actual']) for r in rs.values()})==1
    assert len({r['settlement_verified'] for r in rs.values()})==1
settled={k:rs for k,rs in data.items() if rs[base]['settlement_verified']}
assert len(settled)==source['models'][base]['all']['settled_n']
def metric(rows):
    n=len(rows);sc=[r for r in rows if r['settlement_verified']];s=len(sc)
    if not s:return {'n':n,'settled':s}
    f=sum(r['first_ok'] for r in sc);t=sum(r['second_ok'] for r in sc);b=sum(r['both_ok'] for r in sc)
    return {'n':n,'settled':s,'first_pct':100*f/s,'second_pct':100*t/s,'both_pct':100*b/s,
            'conditional_second_pct':100*b/f if f else None,
            **{m:{'stake':s*stake,'paid':sum(r['paid'+m] for r in sc),'profit':sum(r['paid'+m] for r in sc)-s*stake,
              'roi':100*sum(r['paid'+m] for r in sc)/(s*stake)} for m,stake in [('3t',2400),('3f',400)]}}
def audit(m):
    groups=defaultdict(list)
    for k,rs in settled.items():
        a,b=rs[base],rs[m]
        group='same_pair' if set(a['excluded'])==set(b['excluded']) else 'same_first_different_second' if a['excluded'][0]==b['excluded'][0] else 'different_first'
        groups[group].append((a,b))
    return {g:{'n':len(rows),'baseline':metric([a for a,b in rows]),'challenger':metric([b for a,b in rows]),
          'corrected':sum(not a['both_ok'] and b['both_ok'] for a,b in rows),
          'worsened':sum(a['both_ok'] and not b['both_ok'] for a,b in rows)} for g,rows in groups.items()}
byday=defaultdict(list)
for k,rs in sorted(data.items()):byday[k[0]].append((k,rs))
# Policy learns only on days before the prediction day, and only on paired verified rows.
# 60 days, shrink local difference with 200 pseudo observations of zero gain.
# Choose an alternative only when estimated improvement exceeds 0.5 percentage points.
history=deque();tot=defaultdict(lambda:[0,0]);rows=defaultdict(list);decisions=Counter()
policies=[('national','national'),('venue','venue'),('venue_disagreement','venue_disagreement')]
def context(k,rs,m,scope):
    if scope=='national':return ('all',m)
    if scope=='venue':return (k[1],m)
    return (k[1],m,rs[base]['excluded'][0]==rs[m]['excluded'][0])
def update(day,k,rs,sign):
    if not rs[base]['settlement_verified']:return
    for name,scope in policies:
        for m in names:
            if m==base or set(rs[m]['excluded'])==set(rs[base]['excluded']):continue
            c=(name,context(k,rs,m,scope));tot[c][0]+=sign;tot[c][1]+=sign*(int(rs[m]['both_ok'])-int(rs[base]['both_ok']))
for d,group in sorted(byday.items()):
    day=datetime.date.fromisoformat(d)
    while history and (day-history[0][0]).days>60:
        old,k,rs=history.popleft();update(old,k,rs,-1)
    for k,rs in group:
        rows[base].append(rs[base])
        for name,scope in policies:
            best=base;score=.005
            for m in names:
                if m==base or set(rs[m]['excluded'])==set(rs[base]['excluded']):continue
                n,delta=tot[(name,context(k,rs,m,scope))]
                v=delta/(n+200)
                if n>=100 and v>score:best=m;score=v
            rows[name].append(rs[best]);decisions[name,best]+=1
    for k,rs in group:
        history.append((day,k,rs));update(day,k,rs,1)
assert all(len(r)==len(data) for r in rows.values())
def ci(m):
    # day-cluster bootstrap of paired difference; descriptive historical interval
    by=defaultdict(lambda:[0,0])
    for a,b in zip(rows[base],rows[m]):
        assert a['key']==b['key']
        if a['settlement_verified']:
            v=by[a['key'][0]];v[0]+=int(b['both_ok'])-int(a['both_ok']);v[1]+=1
    x=np.array(list(by.values()));rng=np.random.default_rng(20261210)
    vals=[]
    for _ in range(1000):
        v=x[rng.integers(0,len(x),len(x))].sum(0);vals.append(100*v[0]/v[1])
    return [float(t) for t in np.quantile(vals,[.025,.975])]
report={'research_only':True,'source_report':source['requested_period'],'predicted_n':len(data),'settled_n':len(settled),
        'unsettled_n':len(data)-len(settled),'uncovered_n':source['uncovered_target_n'],
        'direct_model_diagnostics':{m:audit(m) for m in names if m!=base},
        'policies':{m:{'all':metric(rr),'oct_dec':metric([r for r in rr if r['key'][0]>='2026-10-01']),
          'paired_day_bootstrap_ci95_pp':ci(m),'selection_counts':{c:int(n) for (a,c),n in decisions.items() if a==m}} for m,rr in rows.items()},
        'limitations':['No retraining, same already studied retrospective cohort.','Switching history uses earlier dates only; exact exhibition timing not established.','Confidence intervals descriptive and not adjusted for multiple comparisons.','All policies predict every covered race; no real wagering, no production promotion.'],
        'next_hypothesis':'If no reliable paired improvement, diagnose feature-basis mismatch with matched features before additional fitting; require prospective evidence.'}
args.out.mkdir(parents=True,exist_ok=True);(args.out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'predicted':len(data),'settled':len(settled),'policies':report['policies']},ensure_ascii=False))
