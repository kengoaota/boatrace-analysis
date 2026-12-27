"""Phase four. Freeze the equal-budget rule before checking group returns."""
from x20_rolling_20261227 import *
def allocation(e,rank,budget,design):
 # Never take a result, a payout, or the saved third forecast as a ranking input.
 pp=e['orders'][rank][:5]
 if design=='pairfirst':
  options=[p+e['cond'][p][i] for i in range(4) for p in pp]
 elif design=='history':
  options=[p+e['hist'][p][i] for i in range(4) for p in pp]
 else:
  factor={'price':1.,'balance':.5,'spread':.25}[design]
  scores={}
  for p in pp:
   for i,k in enumerate(e['cond'][p]):
    t=p+k
    price=1/e['od3'][t] if e['od3'] else e['m'][rank][p]/(1+i)
    scores[t]=price**factor*(e['m'][rank][p]/(1+i))**(1-factor)
  options=order(scores)
 assert len(options)==len(set(options))==20 and 0<=budget<=10
 return options[:budget]
def equal(g,rank,design):
 out=[]
 for e in g:
  budget=sum(t not in p for p in e['pairs'] for t in e['t'][:2])
  out.append(settle(e,allocation(e,rank,budget,design)))
 return out
def reserve(e,n,mode):
 first=e['orders']['fair'][:5-n]
 if mode=='disagree':
  tail=order({p:e['m']['physical'][p]**1.5/e['m']['market'][p] for p in pairs})
 elif mode=='inverse':
  tail=[p[::-1] for p in first]+e['orders']['second']
 else:
  tail=e['orders'][mode]
 out=(first+[p for p in tail if p not in first])[:5]
 assert len(set(out))==5
 return settle(e,out)
def run():
 rows=prepare();extra(rows);learn(rows)
 g=[e for e in rows if e['pairs'] and e['t']]
 def report(key,z):
  ref=three(z,'old','saved',2)
  assert all(ref)
  result={'old':summary(ref)}
  for m in ['fair','online','physical']:
   for design in ['pairfirst','history','price','balance','spread']:
    bets=equal(z,m,design)
    assert all(x[:3]==y[:3] for x,y in zip(ref,bets))
    result[m+'_'+design]=summary(bets)
  emit('equal_'+key,result)
  emit('reserve_'+key,{name+str(n):summary([reserve(e,n,name) for e in z]) for name in ['inverse','disagree','physical','ex','ability','online_value'] for n in [1,2]})
  if key in ['fb','pre','all','oldformat']:
   emit('unc_'+key,uncertainty(equal(z,'fair','pairfirst'),ref))
 for k,sel in [('all',lambda e:True),('pre',lambda e:e['day']<='2026-12-18'),('mid',lambda e:'2026-12-19'<=e['day']<='2026-12-23'),('late',lambda e:e['day']>='2026-12-24'),('oldformat',lambda e:e['sub']=='other'),('fb',lambda e:e['sub']=='fallback'),('fb3',lambda e:e['sub']=='fallback' and e['day']<'2026-12-27'),('fb27',lambda e:e['sub']=='fallback' and e['day']=='2026-12-27'),('tight',lambda e:e['tight']),('base',lambda e:e['base'])]:
  z=[e for e in g if sel(e)]
  report(k,z)
 # Lock a choice using only the early part; validate it with no more tuning.
 train=[e for e in g if e['day']<='2026-12-18' and e['settled'] and e['settled']<=min(x['decision'] for x in g if x['day']>'2026-12-18')]
 candidates=[(m,d) for m in ['fair','online','physical'] for d in ['pairfirst','history','price','balance','spread']]
 winner=max(candidates,key=lambda p:summary(equal(train,*p))[7])
 out={'choice':winner}
 for k,z in [('train',train),('after',[e for e in g if e['day']>'2026-12-18']),('fb',[e for e in g if e['sub']=='fallback']),('fb27',[e for e in g if e['sub']=='fallback' and e['day']=='2026-12-27'])]:
  old=three(z,'old','saved',2);b=equal(z,*winner)
  out[k]=[summary(old),summary(b),uncertainty(b,old)]
 emit('lock',out)
 emit('done',True)
if __name__=='__main__':run()
