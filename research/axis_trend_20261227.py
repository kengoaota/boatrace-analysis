"""Test rolling accuracy against equal cumulative records, preserving venue-day clusters."""
from x20_validation_20261227 import *
from datetime import datetime,timezone,timedelta
import math
def signed(k):
 return (k>0)-(k<0)
def feature(v,k=3):
 n,h=len(v),sum(v)
 return (n,h,signed(n*sum(v[-k:])-k*h) if n>k else 0)
def init(rows):
 hist=defaultdict(list);day0='2026-12-18';ids=set()
 for e in rows:
  key=e['day'],e['v'];h=hist[key]
  prior=[x for x in h if x['settled'] and x['settled']<=e['decision']]
  assert not any(p['decision']>=e['decision'] for p in prior)
  e['prior']=prior
  e['histories']={m:[x['score'][m] for x in prior if m in x['score']] for m in ['F','E','T','F1','F2','E1','E2','T1','P']}
  e['stats']={m:feature(v) for m,v in e['histories'].items()}
  s=e['stats']
  def above(m,r):
   n,x,_=s[m];return n>=3 and x*10>=r*n
  assert e['tight']==(above('F',7) and above('T',6))
  assert e['base']==(above('F',6) and above('T',5))
  e['valid']=bool(e['t'] and e['pairs'])
  e['fold']='early' if e['day']<=day0 else 'late'
  e['fresh']=datetime.fromtimestamp(e['decision']+420,timezone(timedelta(hours=9))).isoformat()>'2026-12-27T14:31:44+09:00'
  w=e['w'];sc={}
  if e['ax']:
   f,b=e['ax']
   sc.update(F=all(i in w for i in f),E=all(i not in w for i in b),F1=f[0] in w,F2=f[1] in w,E1=b[0] not in w,E2=b[1] not in w)
  if e['t']:sc.update(T=w[2] in e['t'],T1=w[2]==e['t'][0])
  if e['pairs']:sc['P']=w[:2] in e['pairs']
  e['score']=sc;h.append(e)
  assert (e['day'],e['k']) not in ids;ids.add((e['day'],e['k']))
 return rows
def matched(rows,m,k=3,condition=False,rep=0):
 # Up/down observations receive the same pooled weights in each shared (N,H) cell.
 buckets=defaultdict(lambda:defaultdict(list))
 for e in rows:
  if m not in e['score']:continue
  n,h,d=feature(e['histories'][m],k)
  if d:
   key=(n,h,e['kind'] if condition else 0,e['sub'] if condition else 0)
   buckets[key][d].append(e)
 cells=[(s[1],s[-1]) for s in buckets.values() if s[1] and s[-1]]
 if not cells:return None
 keys=sorted(set((e['day'],e['v']) for both in cells for a in both for e in a))
 index={k:i for i,k in enumerate(keys)}
 data=[[[ (index[e['day'],e['v']],int(e['score'][m])) for e in a] for a in both] for both in cells]
 def calc(w):
  u=v=wt=0
  for a,b in data:
   na=sum(w[j] for j,y in a);nb=sum(w[j] for j,y in b)
   if na and nb:
    weight=na*nb/(na+nb)
    u+=weight*sum(w[j]*y for j,y in a)/na
    v+=weight*sum(w[j]*y for j,y in b)/nb
    wt+=weight
  return [round(x*100/wt,2) for x in (u,v,u-v)] if wt else None
 n=len(keys);base=calc([1]*n);rng=random.Random(27);sim=[]
 for i in range(rep):
  w=[0]*n
  for j in rng.choices(range(n),k=n):w[j]+=1
  z=calc(w)
  if z:sim.append(z[2])
 sim.sort()
 return [sum(len(a) for a,b in data),sum(len(b) for a,b in data),*base,[sim[int(len(sim)*t)] for t in [.025,.975]] if sim else None,len(data),n]
def buy(e,pp=None,third=1,start=2):
 if not e['t'] or not (e['pairs'] if pp is None else pp):return None
 ts=[p+t for p in (e['pairs'] if pp is None else pp)[start:] for t in e['t'][:third] if t not in p]
 return settle(e,ts)
def assess(g):
 return [summary([buy(e) for e in g]),summary([buy(e,third=2) for e in g]),summary([settle(e,e['pairs']) for e in g])]
def main():
 rows=init(prepare())
 emit('coverage',[len(rows),sum(e['valid'] for e in rows),sum(e['fresh'] for e in rows),sum(e['fresh'] and e['valid'] for e in rows)])
 for m in ['F','E','T','F1','F2','E1','E2','T1','P']:
  r={str(k):matched(rows,m,k,rep=2000 if k==3 else 0) for k in [1,2,3,4]}
  r['source']=matched(rows,m,3,True)
  for phase in ['early','late']:r[phase]=matched([e for e in rows if e['fold']==phase],m)
  emit('matched'+m,r)
 groups=defaultdict(list)
 for e in rows:
  if not e['valid']:continue
  s=e['stats'];f,b,t=[s[x][2] for x in 'FET']
  if e['tight']:groups['tight'].append(e)
  if e['base']:groups['base'].append(e)
  if e['eligible']:groups['available'].append(e)
  if min(s[x][0] for x in 'FET')<5:continue
  for name,yes in {'count5':True,'Fup':f>0,'Fdown':f<0,'Tup':t>0,'Tdown':t<0,'FupEdown':f>0>b,'FdownTup':f<0<t,'FupTup':f>0 and t>0,'FdownTdown':f<0 and t<0,'allup':min(f,b,t)>0,'alldown':max(f,b,t)<0,'tightup':e['tight'] and f>0 and t>0,'baseup':e['base'] and f>0 and t>0}.items():
   if yes:groups[name].append(e)
 for k,g in groups.items():
  emit('signals'+k,{'all':assess(g),'early':assess([e for e in g if e['fold']=='early']),'late':assess([e for e in g if e['fold']=='late']),'saved':assess([e for e in g if e['kind']=='saved']),'fresh':assess([e for e in g if e['fresh']])})
 emit('done',True)
if __name__=='__main__':main()
