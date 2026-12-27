"""Research-only pair ranking. No G prediction, result or third-lane rank in the predictor."""
from collections import Counter,defaultdict
from itertools import permutations
from math import exp,log
lanes='123456'
pairs=[''.join(p) for p in permutations(lanes,2)]
triples=[''.join(p) for p in permutations(lanes,3)]
def normal(q):
 s=sum(q.values())
 return {k:v/s for k,v in q.items()}
def order(q):
 return sorted(q,key=lambda k:(-q[k],k))
def pool(*items):
 return normal({p:exp(sum(w*log(max(q[p],1e-12)) for q,w in items if q)) for p in pairs})
def pl(a,b):
 u={i:exp(a[i]) for i in lanes};v={i:exp(b[i]) for i in lanes}
 return normal({i+j:u[i]*v[j]/(sum(v.values())-v[i]) for i,j in pairs})
def prices(od2,od3):
 two=normal({p:1/v for p,v in od2.items()}) if od2 else {}
 three=normal({p:sum(1/od3[p+k] for k in lanes if k not in p) for p in pairs}) if od3 else {}
 return two,three
def predict(entry,ex,od2,od3,counts,venue):
 # counts and venue use only prior-day outcomes recorded before the decision.
 lane=[0,1.25,.35,.15,-.1,-.35,-.6];grade={'A1':.32,'A2':.16,'B1':0,'B2':-.16}
 a={};b={};horse={};machine={};show={}
 mean=sum(ex[i][0] for i in lanes)/6 if ex else 0
 for i in lanes:
  pos=lane[int(i)];course=lane[ex[i][1]] if ex else pos
  speed=max(-.9,min(.9,6*(mean-ex[i][0]))) if ex else 0
  if entry:
   win,top2,r,m2,m3=entry[i]
   ability=.35*(win-5)+.018*(top2-35)+grade[r]
   motor=.035*(m2-35)+.012*(m3-50)
  else:ability=motor=0
  horse[i]=pos+ability;machine[i]=pos+motor;show[i]=course+speed
  a[i]=1.32*course+.66*ability+.28*motor+.62*speed
  b[i]=.60*course+.58*ability+.22*motor+.40*speed
 phys=pl(a,b);freq=normal({p:counts[p]+1 for p in pairs})
 loc=normal({p:venue[p]+120*freq[p] for p in pairs})
 strength=pool((phys,.75),(loc,.25)) if sum(counts.values())>=100 else phys
 two,three=prices(od2,od3)
 consensus=pool((two,.4),(three,.6)) if two and three else (three or two)
 hybrid=pool((consensus,.7),(strength,.3)) if consensus else strength
 models=dict(athlete=pl(horse,horse) if entry else {},motor=pl(machine,machine) if entry else {},display=pl(show,show) if ex else {},venue=loc if sum(counts.values())>=100 else {},physical=strength,market=consensus or strength,hybrid=hybrid)
 return models
def reconstruct(pair_dist,od3,trio_counts):
 # Each triple distribution sums back to the original pair probabilities.
 q={}
 for p in pairs:
  cond=normal({p+k:(1/od3[p+k] if od3 else trio_counts[p+k]+4) for k in lanes if k not in p})
  for t,v in cond.items():q[t]=pair_dist[p]*v
 assert abs(sum(q.values())-1)<1e-8
 assert all(abs(sum(q[p+k] for k in lanes if k not in p)-pair_dist[p])<1e-8 for p in pairs)
 return q
