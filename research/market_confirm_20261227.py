"""Correct quoted value using only earlier winners. Test at identical costs."""
from market_timing_20261227 import *
from collections import defaultdict
def cells(x,p):
 q=x['q'][p];o=x['l'][p];r=q/x['m'][p]
 return (0 if o<=10 else 1 if o<30 else 2 if o<100 else 3,0 if r<.85 else 1 if r<1.15 else 2)
def train(g):
 b=defaultdict(lambda:[0.,0,0.])
 for x in g:
  for p,q in x['q'].items():
   z=b[cells(x,p)];z[0]+=q
   if p==x['w']:
    z[1]+=1;z[2]+=x['cash']/(100*x['l'][p])
 return {key:((20+h)/(20+n),(20+t)/(20+h),h) for key,(n,h,t) in b.items()}
def calibrated(x,coeff):
 q=x['q'];prices=x['l']
 info={p:coeff.get(cells(x,p),(1.,1.,0)) for p in q}
 prob=normal({p:v*info[p][0] for p,v in q.items()})
 true_value={p:prob[p]*prices[p]*info[p][1] for p in q}
 raw=normal({p:v*(v/x['m'][p])**.5 for p,v in q.items()})
 rank=order(q);top=rank[:10]
 def best(f):return sorted(top,key=lambda p:(-f[p],-q[p],p))
 adj=best(true_value)
 blend=best({p:true_value[p]*q[p]**.20 for p in top})
 quoted=best({p:raw[p]*prices[p] for p in top})
 corrected=best({p:raw[p]*prices[p]*info[p][1] for p in top})
 n=max(1,min(5,sum(true_value[p]>=1.0 for p in top)))
 return dict(pop=rank[:3],raw=quoted[:3],adjust=corrected[:3],model=adj[:3],blend=blend[:3],single=adj[:1],var=adj[:n],same_n=rank[:n],prob=order(prob)[:3],smart=blend[:n])
def evaluate(d,raw):
 xs=[x for e in raw if (x:=parts(e,d))]
 g=split(xs);coef=train(g['train'])
 emit('fit'+str(d),{str(k):[round(v[0],4),round(v[1],4),v[2]] for k,v in coef.items()})
 for label,z in g.items():
  bets=defaultdict(list);bands=defaultdict(list);moves=defaultdict(list)
  for x in z:
   for name,pp in calibrated(x,coef).items():bets[name].append(ticket(x,pp))
   assert bets['var'][-1][2]==bets['same_n'][-1][2]
   w=x['w'];k,j=cells(x,w)
   bands[k].append(x['cash']/(100*x['l'][w]))
   moves[j].append(x['cash']/(100*x['l'][w]))
  emit('correct'+str(d)+label,{k:result(b) for k,b in bets.items()})
  if label=='test':
   def stats(v):
    s=sorted(v);return [len(s),round(sum(s)/len(s),4),round(s[len(s)//2],4),sum(i<1 for i in s)]
   emit('hist'+str(d),{'band':{str(k):stats(v) for k,v in bands.items()},'flow':{str(k):stats(v) for k,v in moves.items()}})
   emit('ci'+str(d),{k:interval(v) for k,v in bets.items()})
 # No same-day results. Daily updated coefficients and fixed comparisons.
 live=defaultdict(list)
 for day in sorted(set(x['day'] for x in g['test'])):
  test=[x for x in g['test'] if x['day']==day]
  at=min(x['time'] for x in test)
  co=train([x for x in g['all'] if x['day']<day and x['known'] and x['known']<=at])
  for x in test:
   for name,pp in calibrated(x,co).items():live[name].append(ticket(x,pp))
 emit('rolling'+str(d),{k:result(b) for k,b in live.items()})
def cross(raw):
 # Both pools complete at both timestamps. A price discrepancy across pools can close.
 g=defaultdict(lambda:defaultdict(list))
 for e in raw:
  a=parts(e,2);b=parts(e,3)
  if not a or not b:continue
  def agg(q):return {p:sum(q[p+t] for t in lanes if t not in p) for p in pairs}
  m3=agg(b['m']);q3=agg(b['q'])
  for d,x,peer0,peer in [(2,a,m3,q3),(3,b,a['m'],a['q'])]:
   early=x['m'];late=x['q'];r0={p:peer0[p[:2]]/(a['m'] if d==2 else m3)[p[:2]] for p in early};r={p:peer[p[:2]]/(a['q'] if d==2 else q3)[p[:2]] for p in late}
   top=order(late)[:10]
   methods={'base':order(late)[:3],'mix':order({p:late[p]*r[p]**.5 for p in late})[:3]}
   for name,stat in [('gap',r),('repeat',{p:min(r[p],r0[p]) for p in top}),('reverse',{p:1/r[p] for p in top})]:
    methods[name]=sorted(top,key=lambda p:(-stat[p],-late[p],p))[:3]
   for name,z in methods.items():g[str(d)+x['group']][name].append(ticket(x,z))
 for k,v in g.items():emit('cross'+k,{n:result(b) for n,b in v.items()})
def main():
 raw=source()
 for d in (2,3):evaluate(d,raw)
 cross(raw)
 emit('done',True)
if __name__=='__main__':main()
