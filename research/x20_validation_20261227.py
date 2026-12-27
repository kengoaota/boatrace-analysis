from x20_pairs_independent_20261227 import *
import json,gzip,random
from pathlib import Path
def emit(k,v):print('REP',k,json.dumps(v,separators=(',',':')))
def prepare():
 rows=json.loads(gzip.decompress(Path('facts.json.gz').read_bytes()))
 counts=Counter();ven=defaultdict(Counter);tri=Counter()
 past=[];cur=[];day=''
 for e in rows:
  if day!=e['day']:
   day=e['day'];past.extend(cur);cur=[]
   past.sort(reverse=True)
  while past and past[-1][0]<=e['decision']:
   _,v,w=past.pop();counts[w[:2]]+=1;ven[v][w[:2]]+=1;tri[w]+=1
  if e['settled']:cur.append((e['settled'],e['v'],e['w']))
  m=predict(e['entry'],e['ex'],e['od2'],e['od3'],counts,ven[e['v']])
  e['pred']={n:order(q)[:5] for n,q in m.items() if q}
  if e['pairs']:e['pred']['old']=e['pairs']
  if e['mode']=='third_place_marginal_fallback':e['sub']='fallback'
  else:e['sub']='other' if e['pairs'] else 'missing'
  e['cond']={p:sorted([k for k in lanes if k not in p],key=lambda k:(e['od3'][p+k] if e['od3'] else -tri[p+k],k)) for p in pairs}
  e['hist']={p:sorted([k for k in lanes if k not in p],key=lambda k:(-tri[p+k],k)) for p in pairs}
  rec=reconstruct(m['hybrid'],e['od3'],tri)
  e['sorted3']=order(rec)[:10]
  e['prob']=m['hybrid']
  e['pred']['fix']=e['pairs'] if e['sub']=='other' else e['pred']['hybrid']
 return rows
def settle(e,ts):
 if not ts:return None
 size=len(ts[0])
 assert all(len(x)==len(set(x))==size for x in ts) and len(set(ts))==len(ts)
 return (e['day'],e['v'],100*len(ts),(e['pay'] if size==3 else e['pay2']) if e['w'][:size] in ts else 0)
def summary(b):
 b=[x for x in b if x]
 n=len(b);h=sum(x[3]>0 for x in b);s=sum(x[2] for x in b);g=sum(x[3] for x in b)
 z=sorted([x[3] for x in b],reverse=True)
 def pct(num,d):return round(100*num/d,2) if d else None
 return [n,h,pct(h,n),s,g,g-s,pct(g,s),pct(g-sum(z[:3]),s),len(set(x[0] for x in b))]
def two(rows,name,k=5):
 return [settle(e,e['pred'][name][:k]) for e in rows if name in e['pred']]
def tickets(e,name,third='saved',n=1,start=0,k=5):
 pp=e['pred'][name][start:k]
 if third=='saved':return [p+t for p in pp for t in (e['t'] or '')[:n] if t not in p]
 if third=='rank':return e['sorted3'][:k]
 return [p+t for p in pp for t in e[third][p][:n]]
def three(rows,name,third='saved',n=1,start=0,k=5):
 return [settle(e,tickets(e,name,third,n,start,k)) for e in rows if name in e['pred']]
def split(rows):
 return {'all':rows,'fallback':[e for e in rows if e['sub']=='fallback'],'other':[e for e in rows if e['sub']=='other'],'both':[e for e in rows if e['pairs'] and e['t']],'eligible':[e for e in rows if e['pairs'] and e['t'] and e['eligible']],'base':[e for e in rows if e['pairs'] and e['t'] and e['base']],'tight':[e for e in rows if e['pairs'] and e['t'] and e['tight']],'27':[e for e in rows if e['day']=='2026-12-27' and e['pairs']],'24_26':[e for e in rows if '2026-12-24'<=e['day']<'2026-12-27' and e['sub']=='fallback']}

def main():
 rows=prepare()
 for k,g in split(rows).items():
  emit('two'+k,{n:summary(two(g,n)) for n in ['old','athlete','motor','venue','display','physical','market','hybrid','fix']})
  for col in ['saved','cond','hist']:
   emit(col+k,{n:[summary(three(g,n,col,i)) for i in (1,2)] for n in ['old','physical','market','hybrid','fix']})
  emit('p'+k,{n:[summary(two(g,n,i)) for i in range(1,6)] for n in ['old','physical','hybrid']})
  emit('tr'+k,{'345':summary(three(g,'hybrid','saved',1,2)),'345c':summary(three(g,'hybrid','cond',1,2)),'rank':summary(three(g,'hybrid','rank'))})
 emit('done',True)
if __name__=='__main__':main()
