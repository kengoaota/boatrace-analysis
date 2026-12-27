"""Prospective trigger design: use only the current and previous flags, never tomorrow's results."""
from market_gate_audit_20261227 import *
def trace(raw):
 for flag in ['base','tight']:
  history={};events=[];seen=set()
  for e in raw:
   if e.get('new') or not e['eligible'] or not e['pairs'] or not e['t']:continue
   key=(e['day'],e['v']);active=e[flag]
   prev,last,ever=history.get(key,(False,0,False));num=int(e['k'][-2:])
   consecutive=last+1==num
   history[key]=(active,num,ever or active)
   events.append((e,dict(all=True,first=active and not ever,again=active and ever,trigger=active,opened=ever or active,after=ever,after_off=ever and not active,consec=active and prev and consecutive,previous=prev and consecutive,lost=not active and prev and consecutive,never_yet=not ever and not active)))
  for st,n in [(2,1),(0,1),(2,2)]:
   bins=defaultdict(list)
   for e,d in events:
    z=settle(e,[p+k for p in e['pairs'][st:] for k in e['t'][:n] if k not in p])
    if not z:continue
    for k,v in d.items():
     if v:bins[k].append(z)
   values={}
   for k,v in bins.items():
    out=summary(v)
    least=[summary([x for x in v if x[i]!=k0])[6] for i in [0,1] for k0 in set(x[i] for x in v)]
    values[k]=[out,summary([x for x in v if x[0]<='2026-12-18']),summary([x for x in v if x[0]>'2026-12-18']),interval(v),min([x for x in least if x!=None] or [None])]
   emit('trace_'+flag+str(st)+str(n),values)
   # Placebo matching by race number/day across venues, or by entire venue-day.
   if st==2 and n==1:
    for label,blocks in [('round',lambda e:(e['day'],e['k'][3:])),('date',lambda e:e['day']),('site',lambda e:e['v'])]:
     bucket=defaultdict(list);active=Counter()
     for e,d in events:
      z=settle(e,[p+e['t'][0] for p in e['pairs'][2:] if e['t'][0] not in p])
      if z:
       b=blocks(e);bucket[b].append(z);active[b]+=d['trigger']
     groups=[(v,active[k]) for k,v in bucket.items() if active[k]]
     roi=summary(bins['trigger'])[6];null=[];rng=random.Random(6527)
     for _ in range(3000):
      samp=[x for v,n in groups for x in rng.sample(v,n)]
      null.append(100*sum(x[3] for x in samp)/sum(x[2] for x in samp))
     null.sort()
     emit(flag+'_'+label,[len(groups),round(null[75],2),round(null[1500],2),round(null[2924],2),sum(x>=roi for x in null)])
def allraces(raw):
 # Model-only when 2T prices are incomplete; always cover the original 4,070 events.
 from x20_validation_20261227 import prepare
 baseline={(r['day'],r['k']):r for r in prepare()}
 for d in [2,3]:
  xs=[x for e in raw if (x:=parts(e,d))]
  co=train(split(xs)['train']);bins=defaultdict(list)
  for e in raw:
   if e.get('new'):continue
   b=baseline[e['day'],e['k']]
   default=b['pred']['physical'][:3] if d==2 else [p+b['hist'][p][0] for p in b['pred']['physical'][:3]]
   x=parts(e,d)
   prop=actions(x,co)[0]['main'] if x else default
   pop=order(x['q'])[:3] if x else default
   for k,v in [('adjust',prop),('pop',pop),('no_price',default)]:
    z=settle(e,v);bins[k].append(z)
    if e['day']>'2026-12-18':bins[k+'_test'].append(z)
   if x:bins['quoted'].append(settle(e,prop))
   else:bins['missing'].append(settle(e,default))
  assert len(bins['adjust'])==4070
  emit('all'+str(d),{k:summary(v) for k,v in bins.items()})
def run():
 raw=source()
 trace(raw);allraces(raw);emit('done',True)
if __name__=='__main__':run()
