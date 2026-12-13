"""Retrospective only. Run with a research-x20-results date directory.
Uses the saved variable-2 pool, fixed point count and normalized geometric
market blend. EV subset is separate. No predictions are published.
"""
import sys,json,math,itertools,hashlib
from datetime import datetime,timedelta
from pathlib import Path
from collections import defaultdict
BANDS={'20_50':(20,50),'50_100':(50,100),'100_plus':(100,math.inf)}
stamp=datetime.fromisoformat
root=Path(sys.argv[1])
sources={}
def read(name):
 raw=(root/(name+'.json')).read_bytes()
 sources[name]=hashlib.sha256(raw).hexdigest()
 return json.loads(raw)['races']
def records():
 a={r['key']:r for r in read('axis_candidate_replay_v1')}
 m=read('independent120_market_cache_v1')
 for r in read('independent120_rank_source_v1'):
  k=r['key']
  if k not in a or any(a[k][i]!=r[i] for i in ('result_sha256','prediction_sha256')):
   raise ValueError('unpaired replay '+k)
  picks=a[k]['results']
  yield dict(r,fixed=picks['A_fixed_2']['tickets'],free=picks['E_unrestricted_2']['tickets'],market=m.get(k))
T=[''.join(i) for i in itertools.permutations('123456',3)]
groups=defaultdict(list)
errors=defaultdict(lambda:defaultdict(int))
for r in records():
 f,g=r['fixed'],r['free']
 base=f[:1] if set(f)==set(g) else g if f[0]==g[0] else [f[0],g[0]]
 def score(k,t):
  h=r['actual'] in t
  rf=sum(bool(set(x)&set(map(str,r['refunded']))) for x in t)*100
  groups[k].append(dict(key=r['key'],stake=len(t)*100,paid=rf+h*r['payout'],refund=rf,hit=h))
 score('all',base)
 v=r.get('market') or {}
 if not v.get('market'):continue
 m=v['market'];d=stamp(v['cutoff'])-timedelta(minutes=9)
 if not (stamp(m['published_at'])<=stamp(m['odds_at'])<=d and stamp(v['forecast_at'])<=d):continue
 q=r['q'];o=m['quotes'];s=sum(1/a for a in o);b=[math.sqrt(p/(a*s)) for p,a in zip(q,o)]
 score('paired',base)
 pool=sorted(set(f+g),key=lambda t:(-b[T.index(t)],t))
 score('market',pool[:len(base)])
 if sum(b[T.index(t)]*o[T.index(t)] for t in base)>=len(base)*sum(b):score('EV',base)
 for k,(lo,hi) in BANDS.items():
  ids=[i for i,a in enumerate(o) if lo<=a<hi]
  if len(ids)<2:continue
  for name,w in [('base',q),('geometric',b)]:
   ranking=sorted(ids,key=lambda i:(-w[i],i))
   picks=[T[i] for i in ranking[:2]]
   score(k+name,picks)
   if T.index(r['actual']) in ids:
    rank=ranking.index(T.index(r['actual']))+1
    e=errors[k+name]
    e['in_band']+=1
    e['rank_1_2' if rank<=2 else 'rank_3_5' if rank<=5 else 'rank_6_plus']+=1
    if rank>2 and any(set(t)==set(r['actual']) for t in picks):e['order_only']+=1
def metrics(rows):
 stake=sum(r['stake'] for r in rows)
 paid=sum(r['paid'] for r in rows)
 wins=sorted((r['paid']-r['refund'] for r in rows),reverse=True)
 return dict(n=len(rows),hits=sum(r['hit'] for r in rows),profit=paid-stake,stake=stake,paid=paid,
             roi_pct=round(100*paid/stake,2),stress_roi_pct={str(i):round(100*(paid-sum(wins[:i]))/stake,2) for i in (1,3)})
print(json.dumps(dict(policy='variable2-geometric-v1',date=root.name,research_only=True,
                      retrospective=True,errors=errors,sources=sources,metrics={k:metrics(v) for k,v in groups.items()}),indent=2))
