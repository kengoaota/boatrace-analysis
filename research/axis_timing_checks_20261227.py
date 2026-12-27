from timing_deep_20261227 import *
from independent_five_exacta_20261226 import valid,PAIRS
import random
live_ts={}
for line in Path('settlements.txt').read_text().splitlines():
 if line.startswith('@'):ts=int(line[1:])
 elif line:live_ts.setdefault(line,ts)
def market(e):
 cut=e['cut'];day=e['day'];k=e['k'];rev=cut.strftime('%H%M')
 path=f'live/{day}/timed/{k}/{rev}-15.json'
 q=read(Path('live-snapshot')/path).get('pages',{}).get('odds2tf',{}).get('exacta',{})
 at=cut-timedelta(minutes=2)
 if valid(q,cut,at) and 0<live_ts.get(path,0)<=at.timestamp():
  try:
   f=stamp(q['fetched_at']);pub=stamp(q['publisher_at'])
   book={tuple(map(int,k.split('-'))):float(v) for k,v in q['odds'].items()}
   if set(book)==set(PAIRS) and all(isfinite(v) and v>=1 for v in book.values()) and 840<=(cut-f).total_seconds()<=960 and 840<=(cut-pub).total_seconds()<=1020 and pub<=f:
    return [''.join(map(str,t)) for t in sorted(book,key=lambda t:(book[t],t))[:5]]
  except (ValueError,TypeError,KeyError):pass
def strict(e):
 ts=live_ts.get('live/'+e['day']+'/results/'+e['k']+'.json')
 if not ts:return dict(e,at=e['at']+timedelta(days=1))
 return dict(e,at=max(e['at'],datetime.fromtimestamp(ts,e['at'].tzinfo)))
def partition(rows,b,n,keys=['F','T'],inverse=False):
 return [r['bets'][b] for r in rows if b in r['bets'] and rule(r,keys,n)==(not inverse)]
def robustness(a):
 if not a:return {}
 def selector(field):
  keys=sorted(set(x[field] for x in a))
  d={key:summary([x for x in a if x[field]==key]) for key in keys}
  leave=[summary([x for x in a if x[field]!=key])[6] for key in keys] if len(keys)>1 else [None]
  return [d,min(leave),max(leave)]
 groups=defaultdict(list)
 for x in a:groups[x['day'],x['v']].append(x)
 g=[(sum(x['s'] for x in group),sum(x['g'] for x in group)) for group in groups.values()]
 rng=random.Random(1227);sims=[]
 for _ in range(5000):
  s,p=map(sum,zip(*rng.choices(g,k=len(g))))
  if s:sims.append(100*p/s)
 sims.sort()
 return dict(total=summary(a),interval=[round(sims[int(t*len(sims))],2) for t in [.025,.975]],days=selector('day'),venues=selector('v'),no_top3=summary([dict(x,g=0) if i<3 else x for i,x in enumerate(sorted(a,key=lambda x:-x['g']))]))
def test():
 events,c=load()
 for e in events:e['market']=market(e)
 fixed=list(map(strict,events))
 emit('history_audit',[len(live_ts),sum(x['at']>y['at'] for x,y in zip(fixed,events)),sum(bool(e['market']) for e in events)])
 for mode,data in [('strict',fixed),('savedOnly',[dict(e,t=e['t'] if e['kind']=='saved' else None) for e in fixed]),('derivedOnly',[dict(e,t=e['t'] if e['kind']=='derived' else None) for e in fixed]),('market15',[dict(e,pairs=e['market']) for e in fixed]),('delay5',[dict(e,at=e['at']+timedelta(minutes=5)) for e in fixed]),('Xaxis', [dict(e,ax=axes(dict(x,exclusion=x.get('exclusion24'))) if xc else None) for e in fixed for x,xc in [get(e['day']+'/x20_predictions/'+e['k']+'/'+e['cut'].strftime('%H%M')+'/X20_60d_venue_frozen.json',e['cut'],e['k'])]])]:
  rows=replay(data)
  for b in ['2','31','32']:
   emit(mode+b,{k:compare(rows,b,rules[k],ci=(k=='FT')) for k in (rules if mode=='strict' else ['T','FT'])})
   if mode=='strict':
    emit('test'+b,{str(n):[compare(rows,b,rules['FT'],n)[:2],*[compare(rows,b,rules['FT'],n,subset=fn)[:2] for fn in [lambda r:r['e']['day']<='2026-12-20', lambda r:r['e']['day']>'2026-12-20',lambda r:r['e']['kind']=='saved' and r['e']['t']]]] for n in [2,3,4,5]})
    for n in [3,4]:
     emit('robust'+b+str(n),robustness(partition(rows,b,n)))
     emit('inverse'+b+str(n),robustness(partition(rows,b,n,['F1'],True)))
    emit('grid'+b,{f'{f}_{t}':compare(rows,b,['F','T'],3,{'F':f,'T':t})[1] for f in [.5,.6,.7] for t in [.4,.5,.6]})
    emit('points'+b,{str(i):summary([score(x['e'],[p+t for p in x['e']['pairs'][:i] for t in x['e']['t'][:int(b[-1])] if t not in p]) for x in rows if b in x['bets'] and rule(x,['F','T'],3) and any(t not in p for p in x['e']['pairs'][:i] for t in x['e']['t'][:int(b[-1])])]) for i in range(1,6)} if b!='2' else {})
 emit('verified',True)
if __name__=='__main__':test()
def crosscheck():
 events,c=load();events=list(map(strict,events))
 for e in events:e['market']=market(e)
 rows=replay(events)
 for b in ['31','32']:
  for f,t in [(.6,.5),(.7,.6)]:
   def sel(x):return rule(x,['F','T'],3,{'F':f,'T':t})
   picks=[x for x in rows if b in x['bets'] and sel(x)]
   a=[x['bets'][b] for x in picks]
   label=b+('_tight' if f>.6 else '_base')
   emit(label,robustness(a))
   by=[]
   for p in range(5):
    part=[]
    for x in picks:
     e=x['e'];pair=e['pairs'][p];ts=[pair+z for z in e['t'][:int(b[-1])] if z not in pair]
     if ts:part.append(score(e,ts))
    by.append(summary(part))
   emit(label+'_rank',by)
   emit(label+'_splits',{k:summary([x['bets'][b] for x in picks if fn(x['e'])]) for k,fn in [('early',lambda e:e['day']<='2026-12-20'),('late',lambda e:e['day']>'2026-12-20'),('saved',lambda e:e['kind']=='saved'),('minus2venues',lambda e:e['v'] not in ['18','21'])]})
   emit(label+'_matchedMarket', [summary([x['bets'][b] for x in picks if x['e']['market'] and any(z not in pair for pair in x['e']['market'] for z in x['e']['t'][:int(b[-1])])]),summary([score(x['e'],[pair+z for pair in x['e']['market'] for z in x['e']['t'][:int(b[-1])] if z not in pair]) for x in picks if x['e']['market'] and any(z not in pair for pair in x['e']['market'] for z in x['e']['t'][:int(b[-1])])])])
   assert sum(x[3] for x in by)==sum(x['s'] for x in a) and sum(x[4] for x in by)==sum(x['g'] for x in a)
   emit(label+'_bootstrap',compare(rows,b,['F','T'],3,{'F':f,'T':t},True))
  # Measure inverse rule on both halves.
  emit(b+'_lowF1',[summary([x['bets'][b] for x in rows if b in x['bets'] and rule(x,['F1']) is False and (x['e']['day']>'2026-12-20')==p]) for p in [False,True]])
 emit('verified',True)
if __name__=='__main__':crosscheck()

