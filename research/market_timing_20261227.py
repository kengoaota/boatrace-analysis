"""Lock rules using early completed events only. Score actual cash and counterfactual quotes separately."""
from x20_validation_20261227 import *
from math import sqrt
def source():
 raw=json.loads(gzip.decompress(Path('books.json.gz').read_bytes()))
 return sorted(raw,key=lambda e:e['decision'])
def parts(e,d):
 k=str(d);early=e.get(k+'_15') or {};late=e[k+'_late']
 if not early or not late:return
 assert len(early)==len(late)==(30 if d==2 else 120)
 m=normal({p:1/o for p,o in early.items()});q=normal({p:1/o for p,o in late.items()})
 name='B' if e.get('new') else ('A' if e['day']<='2026-12-18' else 'V')
 x={'group':name,'day':e['day'],'v':e['v'],'p':early,'l':late,'m':m,'q':q,'w':e['w'][:d],'cash':e['pay'] if d==3 else e['pay2'],'time':e['decision'],'known':e.get('settled'),'gate':e.get('base'),'tight':e.get('tight')}
 return x
def rank(x):
 q=x['q'];m=x['m'];base=order(q);early=order(m)
 # change in implied mass, not the unnormalized odds ratio
 move={p:q[p]/m[p] for p in q}
 ret={'early':early,'late':base}
 ret['blend']=order({p:(m[p]*q[p])**.5 for p in q})
 ret['follow']=order({p:q[p]*move[p]**.5 for p in q})
 ret['fade']=order({p:m[p]/move[p]**.5 for p in q})
 for n in (5,10,20):
  pool=base[:n]
  ret['in'+str(n)]=sorted(pool,key=lambda p:(-move[p],p))
  ret['out'+str(n)]=sorted(pool,key=lambda p:(move[p],p))
 return ret
def ticket(x,ts):
 assert ts and len(ts)==len(set(ts))
 w=x['w'];hit=w in ts
 return (x['day'],x['v'],100*len(ts),x['cash'] if hit else 0,round(100*x['p'][w]) if hit else 0,round(100*x['l'][w]) if hit else 0)
def result(v):
 if not v:return [0,0,None,0,0,0,None,None,0,None,None,0,0,0]
 s=summary(v);invest=s[3];peak=profit=dd=0
 daily=Counter();venues=Counter()
 for r in v:
  profit+=r[3]-r[2];peak=max(peak,profit);dd=max(dd,peak-profit)
  daily[r[0]]+=r[3]-r[2];venues[r[1]]+=r[3]-r[2]
 return s+[round(100*sum(r[i] for r in v)/invest,2) for i in [4,5]]+[dd,sum(t>0 for t in daily.values()),sum(t>0 for t in venues.values())]
def interval(v):
 buckets=defaultdict(lambda:[0,0])
 for r in v:
  b=buckets[r[:2]];b[0]+=r[2];b[1]+=r[3]
 if len(buckets)<2:return None
 groups=list(buckets.values());rng=random.Random(20261227);stats=[]
 for i in range(3000):
  stake,gross=map(sum,zip(*rng.choices(groups,k=len(groups))))
  stats.append(gross*100/stake)
 stats.sort()
 return [len(groups),round(stats[75],2),round(stats[2924],2)]
def split(xs):
 cutoff=min((x['time'] for x in xs if x['group']=='V'),default=0)
 return {'train':[x for x in xs if x['group']=='A' and x['known'] and x['known']<=cutoff],
 'test':[x for x in xs if x['group']=='V'],'new':[x for x in xs if x['group']=='B'],'all':[x for x in xs if x['group']!='B']}
def choices(g):
 ans=defaultdict(list)
 for x in g:
  for name,o in x['orders'].items():
   for n in [1,3,5]:ans[name+'_'+str(n)].append(ticket(x,o[:n]))
 return ans
def assess(d,rows):
 xs=[x for e in rows if (x:=parts(e,d))]
 for x in xs:x['orders']=rank(x)
 groups=split(xs);emit('count'+str(d),{k:dict(Counter(x['day'] for x in g)) for k,g in groups.items()})
 bets={k:choices(g) for k,g in groups.items()}
 if not bets['train'] or not bets['test']:return
 locked=max(bets['train'],key=lambda k:result(bets['train'][k])[7])
 for k,z in bets.items():
  emit('compare'+str(d)+k,{n:result(v) for n,v in z.items()})
 for key in ['late_5','in10_3','out10_3',locked]:
  z=bets['test'][key]
  emit('check'+str(d)+key,dict(interval=interval(z),by_day={day:result([b for b in z if b[0]==day]) for day in sorted(set(t[0] for t in z))},by_venue={v:result([b for b in z if b[1]==v]) for v in sorted(set(t[1] for t in z))}))
 emit('lock'+str(d),[locked,{k:result(z.get(locked,[])) for k,z in bets.items()}])
def main():
 rows=source()
 emit('quality2',[len(rows),max(x['decision'] for x in rows),sum(bool(x.get('new')) for x in rows)])
 for d in [2,3]:assess(d,rows)
 emit('done',True)
if __name__=='__main__':main()
