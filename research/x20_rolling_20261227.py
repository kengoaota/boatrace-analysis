"""Sequential ranking with rolling-origin training and paired uncertainty."""
from x20_variants_20261227 import *
from math import sqrt
def vec(e):
 lane=[0,1.25,.35,.15,-.1,-.35,-.6]
 ex=e['ex'];entry=e['entry']; grade={'A1':1,'A2':.5,'B1':0,'B2':-.5}
 v={}
 for i in lanes:
  w,t,g,m,f=entry[i] if entry else (5,35,'B1',35,50)
  speed=max(-1.5,min(1.5,8*(sum(v[0] for v in ex.values())/6-ex[i][0]))) if ex else 0.
  v[i]=(lane[int(i)],lane[ex[i][1]] if ex else lane[int(i)],float(i=='1'),(w-5)/2,(t-35)/30,grade[g],(m-35)/20,(f-50)/25,speed)
 result=[]
 for i,j in pairs:
  result.append(v[i]+v[j]+(int(abs(int(i)-int(j))==1),int(i=='1' and j in '23'),log(e['m']['venue'].get(i+j,1/30)*30),log(e['m']['market'][i+j]*30) if e['od3'] or e['od2'] else 0.))
 return result
def dot(x,y):return sum(a*b for a,b in zip(x,y))
def estimate(x,w):
 a=[dot(t,w) for t in x];z=max(a)
 return normal(dict(zip(pairs,[exp(t-z) for t in a])))
def learn(rows):
 init=[.42,.43,.22,.31,.11,.10,.095,.04,.29,.24,.23,.1,.20,.08,.1,.07,.03,.16,.01,.01,.18,.32]
 w=init[:];ss=[2.]*len(w);batch=[];prior=[];day=''
 for e in rows:
  if e['day']!=day:
   prior.extend(batch);batch=[];day=e['day']
   prior.sort(key=lambda x:x[0],reverse=True)
  while prior and prior[-1][0]<=e['decision']:
   at,x,target=prior.pop()
   p=estimate(x,w)
   for i,column in enumerate(zip(*x)):
    grad=column[target]-dot(column,p.values())-.003*(w[i]-init[i])
    ss[i]+=grad*grad
    w[i]+=.11*grad/sqrt(ss[i])
  x=vec(e)
  learned=estimate(x,w);e['m']['online']=learned
  e['orders']['online']=order(learned)
  e['orders']['online_value']=order({p:learned[p]**1.4*e['od2'][p] for p in pairs}) if e['od2'] else order(learned)
  e['orders']['original']=e['pairs']
  e['orders']['replace']=e['pairs'] if e['sub']=='other' else e['orders']['online']
  e['orders']['replace_fair']=e['pairs'] if e['sub']=='other' else e['orders']['fair']
  if e['settled']:batch.append((e['settled'],x,pairs.index(e['w'][:2])))
def uncertainty(a,b):
 group=defaultdict(lambda:[0]*5)
 for x,y in zip(a,b):
  assert x[:3]==y[:3]
  t=group[x[:2]];t[0]+=1;t[1]+=int(x[3]>0)-int(y[3]>0);t[2]+=x[2];t[3]+=x[3]-y[3];t[4]+=x[3]
 groups=list(group.values());rng=random.Random(41227);s=[]
 for i in range(3000):
  n,h,r,d,g=map(sum,zip(*rng.choices(groups,k=len(groups))))
  s.append((100*h/n,100*d/r,100*g/r))
 return [len(groups)]+[[round(sorted(col)[i],2) for i in (75,2924)] for col in zip(*s)]
def metrics(group,n,k=5):
 return [settle(e,e['orders'][n][:k]) for e in group if e['orders'][n]]
def contrast(g,n):
 old=metrics(g,'original');new=metrics(g,n)
 return [summary(old),summary(new),uncertainty(new,old)]
def independent(g):
 before=[e['orders']['online'] for e in g]
 check=[{**e,'pairs':None,'mode':'missing','t':'65','kind':'test','sub':'missing'} for e in g]
 extra(check);learn(check)
 assert all(x==e['orders']['online'] for x,e in zip(before,check))
def race_group(rows):
 out=split(rows)
 out['prior']=[e for e in rows if e['day']<='2026-12-18']
 out['middle']=[e for e in rows if '2026-12-19'<=e['day']<='2026-12-23']
 out['late']=[e for e in rows if e['day']>='2026-12-24']
 out['comparable']=[e for e in rows if e['pairs']]
 out['jointfb']=[e for e in out['fallback'] if e['t']]
 out['fb27']=[e for e in out['fallback'] if e['day']=='2026-12-27']
 return out

def main():
 rows=prepare();extra(rows);learn(rows)
 gs=race_group(rows)
 for k in ['all','prior','middle','late','fallback','24_26','fb27','comparable','base','tight','other','jointfb']:
  g=gs[k]
  emit('head_'+k,{n:summary(metrics(g,n)) for n in ['original','physical','market','fair','second','online','online_value','replace','replace_fair']})
  emit('count_'+k,{str(j):summary(metrics(g,'online',j)) for j in range(1,11)})
  emit('var_'+k,{str(j):summary([settle(e,var(e,'online',j)) for e in g]) for j in ['bands','odds','tier',.6,.8]})
  if k in ['fallback','comparable','jointfb']:
   for n in (['replace','replace_fair'] if k=='comparable' else ['online','fair','ability']):
    emit('interval_'+k+n,contrast(g,n))
  if k in ['prior','middle','late','fallback','base','tight','jointfb','fb27','all']:
   for n in ['online','fair','original']:
    ticketsBy={};ranked=[e for e in g if e['orders'][n]]
    for start in [0,2]:
     for cnt in [1,2]:
      def comb(e,source):
       pp=e['orders'][n][start:5]
       return [p+t for p in pp for t in ((e['t'] or '')[:cnt] if source=='saved' else e['cond'][p][:cnt]) if t not in p]
      for src in ['saved','cond']:
       ticketsBy[src+str(start)+str(cnt)]=summary([settle(e,comb(e,src)) for e in ranked])
    emit('tri_'+k+n,ticketsBy)
 for k in ['fallback','comparable']:
  g=gs[k];emit('venue_'+k,{v:[summary(metrics([e for e in g if e['v']==v],n)) for n in ['original','replace','replace_fair']] for v in sorted(set(e['v'] for e in g))})
 emit('dayfb',{d:[summary(metrics([e for e in gs['fallback'] if e['day']==d],n)) for n in ['original','online','fair']] for d in sorted(set(e['day'] for e in gs['fallback']))})
 independent(rows)
 emit('done',True)
if __name__=='__main__':main()
