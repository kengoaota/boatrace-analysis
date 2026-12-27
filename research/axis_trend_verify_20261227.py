"""Sensitivity and transfer to directly saved ranks; no changes to live forecasts."""
from axis_trend_test_20261227 import *
from x20_equal_20261227 import allocation
from x20_rolling_20261227 import uncertainty
def report(rows):
 for k in (2,4):
  for m in ('F','T','E'):
   emit(m+str(k),[matched(rows,m,k,rep=2000),*[matched([e for e in rows if e['fold']==stage],m,k) for stage in ['early','late']],matched(rows,m,k,True)])
def change(rows):
 # Reuse the last study's frozen rules, with exactly the same stake per race.
 groups=defaultdict(list)
 for e in rows:
  if not e['pairs']:continue
  old=settle(e,e['pairs']);new=reserve(e,2,'ability') if e['sub']=='fallback' else old
  a=buy(e,third=2,start=0)
  b=settle(e,allocation(e,'fair',a[2]//100,'balance')) if a and e['sub']=='fallback' else a
  assert old[:3]==new[:3] and (not a or a[:3]==b[:3])
  for n,yes in [('all',True),('fb',e['sub']=='fallback'),('today',e['sub']=='fallback' and e['day']=='2026-12-27'),('fresh',e['fresh']),('added',e['decision']+420>datetime.fromisoformat('2026-12-27T13:13:00+09:00').timestamp())]:
   if yes:groups[n].append((old,new,a,b))
 for n,group in groups.items():
  out=[]
  for i in [0,2]:
   a=[v[i] for v in group if v[i]];b=[v[i+1] for v in group if v[i+1]]
   out.append([summary(a),summary(b),uncertainty(b,a)])
  emit('matched_'+n,out)
def timing(rows):
 tracks=defaultdict(list);eligible=defaultdict(list);state={}
 for e in rows:
  if not e['valid'] or not e['eligible']:continue
  k=e['day'],e['v'];num=int(e['k'][3:]);old,base=state.get(k,(None,None))
  first=old if old is not None else num if e['tight'] else None
  state[k]=first,num if e['base'] else None
  if (a:=buy(e)):eligible[k].append(a)
  if a and first is not None:
   tracks['since'].append((e,a))
   if num-first<=1:tracks['two'].append((e,a))
   if num-first==1:tracks['next'].append((e,a))
   if num-first>1:tracks['rest'].append((e,a))
  if a and e['base'] and base==num-1:tracks['consecutive'].append((e,a))
  if a and e['base'] and base!=num-1:tracks['nonconsecutive'].append((e,a))
  if a and e['tight']:tracks['tight'].append((e,a))
 for k,z in tracks.items():
  v=[x for e,x in z];count=Counter(x[:2] for x in v)
  rng=random.Random(872);sims=[]
  for _ in range(3000):
   samp=[b for day,n in count.items() for b in rng.sample(eligible[day],n)]
   sims.append(summary(samp)[6])
  sims.sort();r=summary(v)
  venues={venue:summary([x for x in v if x[1]==venue]) for venue in sorted(set(x[1] for x in v))}
  best=sorted(venues,key=lambda v:-venues[v][5])[:2]
  emit('robust_'+k,dict(all=r,first_half=summary([x for e,x in z if e['fold']=='early']),last_half=summary([x for e,x in z if e['fold']=='late']),
     direct=summary([x for e,x in z if e['kind']=='saved']),matched_random=[len(count),sims[75],sims[1500],sims[2924],sum(x>=r[6] for x in sims)],venues=venues,
     without_best=[best,summary([x for x in v if x[1] not in best])]))
def adjust(rows):
 # A single input regime per indicator: compare directly saved rank vs reconstructed only.
 histories=defaultdict(list);bags=defaultdict(list)
 for e in rows:
  if not e['t']:continue
  hist=histories[e['day'],e['v'],e['kind']]
  prior=[r for r in hist if r['settled'] and r['settled']<=e['decision']]
  hist.append(e)
  if not e['pairs']:continue
  t=[p['score']['T'] for p in prior]
  f=[p['score']['F'] for p in prior if 'F' in p['score']]
  if min(len(f),len(t))<3:continue
  for flag,yes in [('all',True),('base',sum(f)*10>=6*len(f) and sum(t)*2>=len(t)),('tight',sum(f)*10>=7*len(f) and sum(t)*10>=6*len(t))]:
   if yes:bags[e['kind']+'_'+flag].append(e)
 for k in ['saved','derived']:
  for tag in ['all','base','tight']:
   g=bags[k+'_'+tag]
   emit('pure_'+k+tag,[len(g),assess(g)])
def main():
 rows=init(prepare());extra(rows)
 report(rows);change(rows);timing(rows);adjust(rows)
 emit('done',True)
if __name__=='__main__':main()
