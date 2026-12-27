"""Compare carryover within a day and across days without choosing venues by realized payout."""
from market_gate_audit_20261227 import *
from x20_validation_20261227 import prepare
from datetime import date,timedelta
def main():
 rows=prepare();hist=defaultdict(list);groups=defaultdict(list);daily=defaultdict(list)
 for e in rows:
  if not (e['eligible'] and e['pairs'] and e['t']):continue
  key=e['day'],e['v'];prev=hist[key];before=bool(prev)
  yesterday=(str(date.fromisoformat(e['day'])-timedelta(days=1)),e['v'])
  if e['tight']:prev.append(e['decision'])
  elapsed=(e['decision']-prev[0])/60 if prev else None
  d={'trigger':e['tight'],'after':before,'since':bool(prev),'tomorrow':bool(hist.get(yesterday)),'control':not before and not e['tight'],'delay20':before and elapsed>=20,'delay60':before and elapsed>=60,'off':before and not e['tight'],'held':before and e['tight']}
  for tag,active in d.items():
   if active:groups[tag].append(e)
  if before:daily[key].append(e)
 def bets(g,name='old',scheme='one'):
  z=[]
  for e in g:
   p=e['pred'][name][2:5]
   if scheme=='pair':t=p
   elif scheme=='cond':t=[a+e['cond'][a][0] for a in p]
   elif scheme=='hist':t=[a+e['hist'][a][0] for a in p]
   else:t=[a+e['t'][0] for a in p if e['t'][0] not in a]
   if t:z.append(settle(e,t))
  return z
 for k,g in groups.items():
  v=bets(g);res={m:summary(bets(g,m)) for m in ['old','market','physical','hybrid']}
  for m in ['pair','cond','hist']:res[m]=summary(bets(g,scheme=m))
  res['saved']=summary(bets([e for e in g if e['kind']=='saved']))
  res['source_counts']=dict(Counter(e['mode'] for e in g))
  res['daily']={day:summary(bets([e for e in g if e['day']==day])) for day in sorted(set(e['day'] for e in g))}
  res['venues']={ven:summary(bets([e for e in g if e['v']==ven])) for ven in sorted(set(e['v'] for e in g))}
  best=sorted(res['venues'],key=lambda v:-res['venues'][v][5])[:2]
  res['removed']=[best,summary(bets([e for e in g if e['v'] not in best]))]
  res['top5zero']=summary([v0 if i>=5 else (*v0[:3],0) for i,v0 in enumerate(sorted(v,key=lambda x:-x[3]))])
  emit('signal_'+k,res)
 # Conditional matched comparisons: same day and R at other venues, with no prior signal.
 ctl=defaultdict(list)
 for e in groups['control']:ctl[e['day'],e['k'][3:]].append(e)
 subset=[];controls=[];rng=random.Random(20261227)
 for e in groups['after']:
  z=bets(ctl[e['day'],e['k'][3:]])
  if z and bets([e]):subset+=bets([e]);controls.append(z)
 sim=[]
 for _ in range(3000):
  x=[rng.choice(z) for z in controls]
  sim.append(summary(x)[6])
 sim.sort();emit('control_match',[summary(subset),[sim[i] for i in (75,1500,2924)],len(set((b[0],b[1]) for b in subset))])
 emit('done',True)
if __name__=='__main__':main()
