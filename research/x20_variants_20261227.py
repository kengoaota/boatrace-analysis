"""Phase 2. Decisions depend only on previous results and seven-minute inputs."""
from x20_validation_20261227 import *
def extra(rows):
 counts=Counter();ven=defaultdict(Counter)
 cur=[];past=[];day=''
 hist=defaultdict(list)
 for e in rows:
  if day!=e['day']:
   day=e['day'];past.extend(cur);cur=[];past.sort(reverse=True)
  while past and past[-1][0]<=e['decision']:
   _,v,w=past.pop();counts[w[:2]]+=1;ven[v][w[:2]]+=1
  m=predict(e['entry'],e['ex'],e['od2'],e['od3'],counts,ven[e['v']])
  two,three=prices(e['od2'],e['od3']);ex=m['display'] or m['physical'];ability=m['athlete'] or m['physical']
  m['ability']=ability
  m['ex']=ex
  m['plain']=pool((ex,.35),(ability,.55),(m['motor'] or m['physical'],.1))
  m['second']=pool((m['physical'],.6),(m['market'],.4))
  m['cross']=three or two or m['physical']
  m['fair']=pool((three or m['physical'],.65),(ability,.35))
  if e['settled']:cur.append((e['settled'],e['v'],e['w']))
  e['m']=m
  # Compare fixed and variable points with the exact same starting score.
  e['orders']={name:order(q) for name,q in m.items() if q}
  e['orders']['value']=order({p:q**1.5*e['od2'][p] for p,q in m['second'].items()}) if two else e['orders']['second']
  e['orders']['value3']=order({p:q**1.5/three[p] for p,q in m['physical'].items()}) if three else e['orders']['physical']
  e['gates']={}
  for name in ['physical','market','hybrid']:
   key=(day,e['v'],name);history=hist[key]
   prev=[x for x in history if x[0]<=e['decision']]
   n=len(prev);f=sum(x[1] for x in prev);t=sum(x[2] for x in prev)
   e['gates'][name]=[n>=3,n>=3 and f*10>=6*n and t*2>=n,n>=3 and f*10>=7*n and t*10>=6*n]
   q=m[name]
   tq=reconstruct(q,e['od3'],Counter({p+k:3-i for p,ks in e['hist'].items() for i,k in enumerate(ks)}))
   # For missing market, fixed prior third ranks only (not future frequencies).
   joint={i+j:sum(x for tri,x in tq.items() if i in tri and j in tri) for i,j in pairs if i<j}
   fixed=order(joint)[0];third=order({i:sum(x for tri,x in tq.items() if tri[-1]==i) for i in lanes})
   e['t_'+name]=third[:2]
   if e['settled']:history.append((e['settled'],all(i in e['w'] for i in fixed),e['w'][2] in third[:2]))
def var(e,name,kind):
 q=e['m'][name];pp=e['orders'][name]
 if kind=='bands':
  z=1/q[pp[0]];n=1 if z<3 else 2 if z<6 else 5
 elif kind=='odds':
  z=e['od2'].get(pp[0],.75/q[pp[0]]);n=1 if z<=3.5 else 3 if z<=6 else 5
 elif kind=='tier':
  z=e['od2'].get(pp[0],.75/q[pp[0]]);n=1 if z<=10 else 3 if z<30 else 5
 else:
  n=1
  while n<10 and sum(q[p] for p in pp[:n])<kind:n+=1
 return pp[:n]
def evaluate():
 rows=prepare();extra(rows)
 gs=split(rows)
 gs['pre']=[e for e in rows if e['day']<='2026-12-18']
 gs['mid']=[e for e in rows if '2026-12-19'<=e['day']<='2026-12-23']
 gs['last']=[e for e in rows if e['day']>='2026-12-24']
 gs['27fb']=[e for e in gs['fallback'] if e['day']=='2026-12-27']
 for group in ['all','pre','mid','last','fallback','24_26','27fb','tight','base','other']:
  g=gs[group]
  emit('pairs_'+group,{n:summary([settle(e,e['orders'][n][:5]) for e in g]) for n in ['ability','ex','plain','physical','market','hybrid','second','cross','fair','value','value3']})
  if group not in ['tight','base','other']:
   for n in ['physical','market','hybrid']:
    metrics={str(k):summary([settle(e,e['orders'][n][:k] if isinstance(k,int) else var(e,n,k)) for e in g]) for k in [1,2,3,4,5,6,7,8,9,10,'bands','odds','tier',.6,.8]}
    emit(n+'_'+group,metrics)
  if group in ['all','pre','mid','last','fallback','27fb']:
   for name in ['physical','market','hybrid']:
    def ticket(e,c):
     pp=e['orders'][name][:5]
     if c=='two':return pp
     if c=='cond':return [p+e['cond'][p][0] for p in pp]
     return [p+t for p in (pp[2:] if c=='345' else pp) for t in e['t_'+name][:(2 if c=='double' else 1)] if t not in p]
    emit('gate_'+name+'_'+group,{str(i):{c:summary([settle(e,ticket(e,c)) for e in g if e['gates'][name][i]]) for c in ['two','cond','single','double','345']} for i in range(3)})
 emit('done',True)
if __name__=='__main__':evaluate()
