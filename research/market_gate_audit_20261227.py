"""Tie-aware robustness and equal-day checks of the historical gates."""
from market_confirm_20261227 import *
def actions(x,coef):
 q=x['q'];top=order(q)[:10]
 gain={p:round(math.prod(coef.get(cells(x,p),(1.,1.,0))[:2]),10) for p in top}
 rank=sorted(top,key=lambda p:(-gain[p],-q[p],p))
 rev=sorted(top,key=lambda p:(-gain[p],q[p],p))
 no_tie=calibrated(x,coef)['model']
 up=[p for p in top if gain[p]>gain[rank[2]]]
 tied=[p for p in top if gain[p]==gain[rank[2]]]
 left=3-len(up)
 prop=1 if x['w'] in up else left/len(tied) if x['w'] in tied else 0
 op={'main':rank[:3],'reversed':rev[:3],'uncorrected':no_tie,'pop':top[:3]}
 for n in (1,2,4,5):op['n'+str(n)]=rank[:n]
 return op,prop,len(tied)>left
import math
def checks(d,rows):
 xs=[x for e in rows if (x:=parts(e,d))];groups=split(xs)
 coef=train(groups['train'])
 for label,g in groups.items():
  opt=defaultdict(list);hits=profit=ntie=changes=0
  for x in g:
   op,w,tie=actions(x,coef)
   ntie+=tie;changes+=set(op['main'])!=set(op['uncorrected'])
   hits+=w;profit+=w*x['cash']
   for name,ts in op.items():opt[name].append(ticket(x,ts))
  if not g:continue
  emit('tie'+str(d)+label,[ntie,changes,round(100*profit/(300*len(g)),2),round(100*hits/len(g),2),{name:result(v) for name,v in opt.items()}])
  if label=='test':
   main=opt['main']
   def divided(j):
    keys=sorted(set(e[j] for e in main))
    s={k:result([e for e in main if e[j]==k]) for k in keys}
    loo=[result([e for e in main if e[j]!=k])[6] for k in keys]
    return [s,min(loo),max(loo)]
   emit('stable'+str(d),[interval(main),divided(0),divided(1)])
   rolling=[];retrain=[]
   for day in sorted(set(x['day'] for x in g)):
    select=[x for x in g if x['day']==day]
    first=min(x['time'] for x in select)
    fit=[x for x in groups['all'] if x['day']<day and x['known'] and x['known']<=first]
    co=train(fit)
    for x in select:
     rolling.append(ticket(x,actions(x,co)[0]['main']))
   emit('updated'+str(d),result(rolling))
def gate(rows):
 g=[e for e in rows if not e.get('new') and e['pairs'] and e['t'] and e['eligible']]
 def bet(e,style):
  start,thirds=style
  picks=[p+t for p in e['pairs'][start:] for t in e['t'][:thirds] if t not in p]
  return settle(e,picks)
 styles=[(0,1),(0,2),(2,1),(2,2)]
 for name in ['base','tight']:
  arr=[e for e in g if e[name]]
  dates=sorted(set(e['day'] for e in arr))
  match=defaultdict(list);by=defaultdict(list)
  for e in g:by[e['day'],e['v']].append(e)
  for st in styles:
   group=[e for e in arr if bet(e,st)]
   v=[bet(e,st) for e in group]
   def sub(z):return summary([bet(e,st) for e in z if bet(e,st)])
   one={};others=[];place_groups=[];same_day=[]
   for key,ll in by.items():
    ls=[e for e in ll if e[name] and bet(e,st)]
    if not ls:continue
    one[key]=ls[0]
    others+=[e for e in ll if not e[name]]
    place_groups.append(([bet(e,st) for e in ll if bet(e,st)],len(ls)))
   # Random selections preserve #races within each venue-day; diagnostic, not a formal test.
   rng=random.Random(1227);ref=[]
   for _ in range(2500):
    values=[v0 for a,n in place_groups for v0 in rng.sample(a,n)]
    ref.append(100*sum(x[3] for x in values)/sum(x[2] for x in values))
   ref.sort()
   z=summary(v);out={'full':z,'pre':sub([e for e in group if e['day']<='2026-12-18']),'post':sub([e for e in group if e['day']>'2026-12-18']),'saved':sub([e for e in group if e['kind']=='saved']),'interval':interval(v),'first':sub(list(one.values())),'other_same_day':sub(others),'random':[len(place_groups),round(ref[62],2),round(ref[1250],2),round(ref[2437],2),sum(x>=z[6] for x in ref)],'other':sub([e for e in g if not e[name]])}
   if st==(2,1):
    out['days']={day:sub([e for e in group if e['day']==day]) for day in dates}
    out['v']={k:sub([e for e in group if e['v']==k]) for k in sorted(set(x['v'] for x in group))}
    out['quotes']=result([ticket(x,[p+e['t'][0] for p in e['pairs'][2:] if e['t'][0] not in p]) for e in group if (x:=parts(e,3))])
   emit(name+str(st[0])+str(st[1]),out)
def main():
 rows=source()
 for d in (2,3):checks(d,rows)
 gate(rows)
 emit('done',True)
if __name__=='__main__':main()
