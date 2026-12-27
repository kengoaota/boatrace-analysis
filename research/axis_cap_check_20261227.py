"""Audit selected rules, keeping an exact-stake random subset comparator."""
from axis_stops_caps_20261227 import *
from x20_variants_20261227 import prepare,extra
from x20_equal_20261227 import allocation,reserve

def restrict(e,t,n):
 return sorted(t,key=e['od3'].get)[:n] if e['od3'] and min(e['od3'].values())<=10 else t
def mean_check(g,ref,cap):
 # Exact expectation under uniform sampling of a subset of the same size per race.
 g=[e for e in g if e[ref] and len(e[cap])<len(e[ref])]
 if not g:return []
 assert all(set(e[cap])<=set(e[ref]) for e in g)
 t=summ(g,cap);full=summ(g,ref);s=t[3];gain=0;nhit=0
 net=defaultdict(float);byday=defaultdict(float)
 for e in g:
  p=len(e[cap])/len(e[ref])
  u=settle(e,e[ref])[3]*p
  nhit+=int(e['w'] in e[ref])*p
  actual=settle(e,e[cap])[3]
  gain+=u;net[e['key']]+=actual-u;byday[e['day']]+=actual-u
 sim=[];rng=random.Random(739)
 for _ in range(4000):sim.append(sum(rng.choices(list(net.values()),k=len(net))))
 return [full,t,[round(x,2) for x in (nhit,gain,gain-s,gain*100/s,t[4]-gain)],quant(sim),sum(v>0 for v in byday.values()),len(byday)]
def stability(g,m):
 r=summ(g,m)
 dates=sorted(set(e['day'] for e in g))
 venues=sorted(set(e['v'] for e in g))
 if not dates:return []
 days=[summ([e for e in g if e['day']==i],m) for i in dates]
 loc=[summ([e for e in g if e['v']==i],m) for i in venues]
 def sub(q):
  return [sum(b[5]>0 for b in q),sum(b[0]>0 for b in q),min([round(100*(r[4]-b[4])/(r[3]-b[3]),2) for b in q if r[3]>b[3]],default=None)]
 return [sub(days),sub(loc),compare(g,m)]
def panel(rows):
 # Reuse the previously tested pre-race fallback repair.
 fields=['day','v','k','decision','settled','od2','od3','entry','ex','mode','pairs','t','w','pay','pay2']
 items=[{k:e[k] for k in fields} for e in rows]
 Path('facts.json.gz').write_bytes(gzip.compress(json.dumps(items).encode(),mtime=0))
 base=prepare();extra(base)
 for e,p in zip(rows,base):
  assert (e['day'],e['k'])==(p['day'],p['k'])
  fix=p['sub']=='fallback'
  if e['pairs']:
   e['replace2']=list(dict.fromkeys(p['orders']['fair'][:3]+p['orders']['ability']))[:5] if fix else e['pairs']
   if fix:assert settle(e,e['replace2'])==reserve(p,2,'ability')
   e['smaller2']=e['replace2'][:2] if e['od2'] and min(e['od2'].values())<=10 else e['replace2']
  if not e['valid']:continue
  allfair=allocation(p,'fair',len(e['wide']),'balance')
  e['fair2']=sorted(allfair,key=e['od3'].get)[:2] if e['od3'] else []
  e['correct']=allfair if fix else e['wide']
  assert len(e['correct'])==len(e['wide'])
  e['cheap']=bool(e['od3']) and min(e['od3'].values())<=10
  e['raw3']=restrict(e,e['wide'],3)
  for n in [1,2,3,4,5]:e['caps'+str(n)]=restrict(e,e['correct'],n)
  e['thin']=restrict(e,e['narrow'],1)
  e['pri']=e['narrow'][:1] if e['cheap'] else e['narrow']
  e['small']=restrict(e,e['narrow'],2)
  e['combo']=e['caps3'] if fix else e['thin']
  e['fm']=fix
def out(rows):
 two=[e for e in rows if e['pairs']]
 valid=[e for e in rows if e['valid']]
 slim=[e for e in valid if e['narrow']]
 def results(g,names):
  return {m:summ(g,m) for m in names.split(' ')}
 def part(g):
  for tag,rule in [('all',lambda e:True),('pre',lambda e:not e['new']),('new',lambda e:e['new']),('early',lambda e:e['fold']=='early'),('late',lambda e:e['fold']=='late'),('saved',lambda e:e['saved']),('derived',lambda e:e['kind']=='derived'),('lastday',lambda e:e['day']==DAY)]:
   yield tag,[e for e in g if rule(e)]
 for key,g in part(two):emit('duo_'+key,results(g,'pairs replace2 smaller2'))
 for key,g in part(valid):emit('broad_'+key,results(g,'wide raw3 correct caps1 caps2 caps3 caps4 caps5'))
 for key,g in part(slim):emit('slim_'+key,results(g,'narrow thin pri small combo'))
 for key,g in [('all',valid),('direct',[e for e in valid if e['saved']]),('old',[e for e in valid if not e['saved']])]:
  emit('same_'+key,{b:mean_check(g,a,b) for a,b in [('wide','raw3'),('correct','caps3'),('narrow','thin'),('narrow','pri')]})
  emit('difference_'+key,{b:compare(g,a,b) for a,b in [('wide','raw3'),('correct','caps3'),('wide','caps3'),('narrow','thin')]})
 emit('stability',{m:stability(slim if m in ['thin','pri','combo'] else valid,m) for m in ['thin','pri','combo','raw3','caps3']})
 emit('low_fb',results([e for e in valid if e['fm'] and e['cheap']],'wide raw3 correct caps1 caps2 caps3 caps4 caps5'))
 emit('saved_dates',{d:results([e for e in valid if e['saved'] and e['day']==d],'wide raw3 correct caps3 thin') for d in sorted(set(e['day'] for e in valid if e['saved']))})
 emit('byvenue',{v:results([e for e in valid if e['v']==v],'wide raw3 caps3 narrow thin pri') for v in sorted(set(e['v'] for e in rows))})
 emit('daily',{d:results([e for e in valid if e['day']==d],'wide raw3 caps3 narrow thin pri') for d in sorted(set(e['day'] for e in valid))})
 emit('done',True)
def pair_stress(rows):
 # All methods risk exactly two tickets on the same races. No change to production.
 g=[e for e in rows if e['valid'] and e['od3']]
 for e in g:
  e['best']=sorted(e['od3'],key=e['od3'].get)[:2]
  e['old2']=sorted(e['wide'],key=e['od3'].get)[:2]
  assert len(e['old2'])==len(e['fair2'])==2
 def panel2(g):
  return {m:summ(g,m) for m in ['old2','best','fair2']}
 def study(k,z):
  emit('sensitivity_'+k,{c:panel2([e for e in z if min(e['od3'].values())<=c]) for c in [8,9,10,11,12]})
  low=[e for e in z if e['cheap']]
  emit('win_'+k,{'stable':stability(low,'fair2'),'vsMarket':compare(low,'best','fair2'),'vsOld':compare(low,'old2','fair2'),'identical':sum(set(e['best'])==set(e['fair2']) for e in low),'changed':panel2([e for e in low if set(e['best'])!=set(e['fair2'])]),'first':panel2([e for e in low if e['day']<='2026-12-18']),'last':panel2([e for e in low if e['day']>'2026-12-18']),'new':panel2([e for e in low if e['new']]),'regular':panel2([e for e in z if not e['cheap']]),'days':{d:panel2([e for e in low if e['day']==d]) for d in sorted(set(e['day'] for e in low))}})
 study('all',g)
 study('derived',[e for e in g if not e['saved']])
 study('saved',[e for e in g if e['saved']])
 emit('stress_venue',{v:panel2([e for e in g if e['cheap'] and e['v']==v]) for v in sorted(set(e['v'] for e in g))})
 # No race is dropped from the broad or narrow reference strategy.
 for e in rows:
  if not e['valid']:continue
  for m in ['best','fair2','old2']:
   e['wide_'+m]=e[m] if e['cheap'] else e['wide']
   e['slim_'+m]=e[m] if e['cheap'] else e['narrow']
 for k in ['wide','slim']:
  z=[e for e in rows if e['valid'] and (k=='wide' or e['narrow'])]
  emit('counter_'+k,{m:summ(z,k+'_'+m) for m in ['best','fair2','old2']})
 sensitivity={}
 slim=[e for e in rows if e['narrow']]
 for c in (8,9,10,11,12):
  for e in slim:e['lim']=e['narrow'][:1] if e['od3'] and min(e['od3'].values())<=c else e['narrow']
  sensitivity[c]={tag:summ([e for e in slim if f(e)],'lim') for tag,f in [('all',lambda e:True),('saved',lambda e:e['saved']),('early',lambda e:e['fold']=='early'),('late',lambda e:e['fold']=='late')]}
 emit('one_limits',sensitivity)
 assert sensitivity[10]['all']==summ(slim,'pri')
 emit('stress_done',True)
def main():
 rows=read_rows()
 panel(rows)
 out(rows)
 pair_stress(rows)
if __name__=='__main__':main()
