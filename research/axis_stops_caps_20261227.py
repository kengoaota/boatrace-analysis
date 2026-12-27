"""Retrospective, research only. Pre-race timing and point counts are separate.
Use the frozen common inputs from the prior seven-minute test until Dec 26.
Only the last day's observations are refreshed. Single yen unit per pick is 100.
"""
from axis_trend_20261227 import init,settle,summary,emit
from collections import Counter,defaultdict
from pathlib import Path
import gzip, json, hashlib, random, math, subprocess
from datetime import datetime, timedelta, timezone
JP=timezone(timedelta(hours=9))
DAY='2026-12-27'
PRIOR='fb259ee1c7abb6fec155235c9344ec1853d5c7bd'
def read_rows():
 old=Path('original.gz').read_bytes()
 if hashlib.sha256(old).hexdigest()!='a3c26d954eb708ccea007701893b9c9bff447814c5d20d9267580bc0f68ae4c7':
  raise ValueError('Input does not match prior research freeze')
 baseline=json.loads(gzip.decompress(old))
 daily=json.loads(gzip.decompress(Path('trend.json.gz').read_bytes()))
 assert daily and all(e['day']==DAY for e in daily)
 changes=subprocess.check_output(['git','-C','live-snapshot','diff','--name-status','--no-renames',PRIOR,'HEAD','--','live/'+DAY+'/results/'],text=True)
 diff=[s.split('\t') for s in changes.splitlines() if s]
 latest={Path(p).stem for op,p in diff if op=='A'}
 rows=init([e for e in baseline if e['day']<DAY]+daily)
 prev=[];new=[]
 for e in rows:
  e['new']=e['day']==DAY and e['k'] in latest
  (new if e['new'] else prev).append(e)
  e['num']=int(e['k'][3:]);e['key']=(e['day'],e['v'])
  e['saved']=e['kind']=='saved' and bool(e['t'])
  e['narrow']=[];e['wide']=[]
  if e['valid']:
   e['narrow']=[p+e['t'][0] for p in e['pairs'][2:] if e['t'][0] not in p]
   e['wide']=[p+t for p in e['pairs'] for t in e['t'] if t not in p]
   assert len(e['pairs'])==len(set(e['pairs']))==5
  if e['new']:assert e['decision']+420>datetime.fromisoformat('2026-12-27T18:22:00+09:00').timestamp()
 def stats(g):
  return [len(g),len(set(e['v'] for e in g)),sum(bool(e['pairs']) for e in g),sum(e['valid'] for e in g),sum(e['valid'] and e['eligible'] for e in g),sum(e['valid'] and e['base'] for e in g),sum(e['valid'] and e['tight'] for e in g),sum(bool(e['od3']) and e['valid'] for e in g)]
 emit('frozen',[stats(prev),stats(new),stats(rows),dict(Counter(op for op,p in diff)),datetime.fromtimestamp(max(e['decision'] for e in rows)+420,JP).isoformat()])
 emit('new_keys',[e['k'] for e in new])
 emit('recheck',[summ(prev,'pairs'),summ(prev,'wide')])
 return rows
def summ(g,m):
 return summary([settle(e,e[m]) for e in g if e[m]])
def quant(s):
 s=sorted(s)
 return [round(s[int(len(s)*q)],2) for q in (.025,.5,.975)] if s else []
def compare(g,first,second=None):
 # paired change in total profit and return rate, resampling venue-day blocks
 agg=defaultdict(lambda:[0,0,0,0])
 for e in g:
  a=settle(e,e[first]);b=settle(e,e[second]) if second else None
  t=agg[e['key']]
  for i,x in [(0,a),(2,b)]:
   if x:t[i]+=x[2];t[i+1]+=x[3]
 blocks=list(agg.values());rng=random.Random(71227);nets=[];rois=[]
 if not blocks:return []
 for _ in range(2000):
  a,b,c,d=map(sum,zip(*rng.choices(blocks,k=len(blocks))))
  nets.append((d-c)-(b-a) if second else b-a)
  if a and (c or not second):rois.append(100*(d/c-b/a if second else b/a))
 return [len(blocks),quant(nets),quant(rois)]
def runs(rows,signal):
 # Stop after a hit or after two misses only once those results were known.
 series=defaultdict(list);starts={};history=defaultdict(list);fired=set();last={};burn=set()
 for e in rows:
  if not e['valid'] or not e['eligible']:continue
  key=e['key'];n=e['num']
  if key not in starts and e[signal]:starts[key]=n
  if key not in starts:continue
  i=n-starts[key];assert i>=0
  prior=[p for p in history[key] if p['settled'] and p['settled']<=e['decision']]
  assert all(p['decision']<e['decision'] for p in prior)
  if (i and last.get(key)!=n-1) or not e[signal]:burn.add(key)
  last[key]=n
  if len(prior)>=2 and all(p['w'] not in p['narrow'] for p in prior[-2:]):fired.add(key)
  if not e['narrow']:continue
  series['all'].append(e);series['at'+str(i)].append(e)
  for k in [1,2,3,4,5,6]:
   if i<k:series['n'+str(k)].append(e)
  if i>=2:series['rest'].append(e)
  if e[signal]:series['while'].append(e)
  if key not in burn:series['continuous'].append(e)
  if key not in fired:series['miss2'].append(e)
  if not any(p['w'] in p['narrow'] for p in prior):series['hit'].append(e)
  if i==1 and not prior:series['pending'].append(e)
  history[key].append(e)
 return series
def timing(rows,signal):
 seq=runs(rows,signal)
 emit('duration_'+signal,{k:summ(s,'narrow') for k,s in seq.items()})
 emit('third_'+signal,{k:summ(s,'wide2') for k,s in seq.items() if k in ['n1','n2','n3','n4','all','rest']})
 emit('phase_'+signal,{k:[summ([e for e in seq[k] if e['fold']==phase],'narrow') for phase in ['early','late']] for k in ['n1','at1','n2','at2','rest','all','hit','miss2']})
 emit('blocks_'+signal,{k:compare(seq[k],'narrow') for k in ['n1','at1','n2','at2','rest','all']})
 emit('transfer_'+signal,{k:[summ([e for e in seq[k] if e['saved']],'narrow'),summ([e for e in seq[k] if e['new']],'narrow')] for k in ['n1','n2','all']})
 if signal=='tight':
  emit('venues',{v:[summ([e for e in seq[k] if e['v']==v],'narrow') for k in ['n2','rest']] for v in sorted(set(e['v'] for e in rows))})
  emit('location',dict(Counter(e['num'] for e in seq['n1'])))
  emit('windows',[[e['day'],e['k'],e['kind'],e['narrow'],e['w'],e['pay'] if e['w'] in e['narrow'] else 0] for e in seq['n2']])
  emit('prior_window',summ([e for e in seq['n2'] if not e['new']],'narrow'))
  emit('pending',[len(seq['at1']),len(seq['pending'])])
 return seq
def classify(o):
 return 0 if o<=10 else 1 if o<30 else 2
def captest(rows,mode,seq):
 # Race band uses the shortest pre-race market price across the full field.
 # No use of the winning odds for ranking or defining groups.
 pool=[e for e in rows if e[mode]]
 od='od2' if mode=='pairs' else 'od3'
 ok=[e for e in pool if e[od]]
 label=['low','mid','high']
 limits={'narrow':[1,2,3],'wide':[3,5,10],'pairs':[2,3,5]}[mode]
 for e in ok:
  book=e[od];ts=e[mode];band=classify(min(book.values()))
  e['band']=band
  low=limits[band];ordered=sorted(ts,key=lambda p:book[p])
  e['all']=ts;e['priority']=ts[:low];e['market']=ordered[:low]
  e['low_only']=ordered[:limits[0]] if band==0 else ts
  e['drop_low']=[p for p in ts if book[p]>10]
  e['one_third']=([p+e['t'][0] for p in e['pairs'] if e['t'][0] not in p] if mode=='wide' and band==0 else ts)
  for i in range(1,1+max(limits)):e['m'+str(i)]=ordered[:i]
  for i in range(3):e['quote'+str(i)]=[p for p in ts if classify(book[p])==i]
 def comp(g,opts):return {k:summ(g,k) for k in opts}
 def subset(name,g):
  out=comp(g,['all','priority','market','low_only','drop_low','one_third'])
  assert out['market'][3]==out['priority'][3]
  emit(mode+'_'+name,out)
 emit('coverage_'+mode,[summ(pool,mode),summ(ok,mode),summ([e for e in pool if not e[od]],mode)])
 subset('whole',ok)
 for name,group in [('saved',[e for e in ok if e['saved']]),('old',[e for e in ok if e['kind']=='derived']),('extra',[e for e in ok if e['new']]),('eligible',[e for e in ok if e['eligible']]),('base',[e for e in ok if e['base']]),('two',[e for e in seq['n2'] if e[od]]),('since',[e for e in seq['all'] if e[od]])]:
  subset(name,group)
 emit('odds_'+mode,comp(ok,['quote0','quote1','quote2']))
 for i,name in enumerate(label):
  g=[e for e in ok if e['band']==i]
  emit(mode+'_'+name,comp(g,['all','priority','market','one_third']+['m'+str(n) for n in range(1,max(limits)+1)]))
  if i==0:
   emit(mode+'_low_split',{k:comp([e for e in g if e['kind']==k],['all','priority','market','one_third']) for k in ['saved','derived']})
   emit(mode+'_low_ci',compare(g,'all','market'))
 emit(mode+'_ci',compare(ok,'all','market'))
 emit(mode+'_venue',{v:comp([e for e in ok if e['v']==v],['all','market']) for v in sorted(set(e['v'] for e in rows))})
 # Preserve the full denominator by leaving original tickets in place when prices are absent.
 for e in pool:
  if not e[od]:
   for name in ['market','priority','low_only','one_third']:e[name]=e[mode]
 emit(mode+'_full',comp(pool,[mode,'market','priority','low_only','one_third']))
def signal_audit(rows):
 def receipt(g):
  def score(k):
   v=[e['score'][k] for e in g if k in e['score']]
   return [sum(v),len(v),round(100*sum(v)/len(v),2) if v else None]
  def meets(e,k,r):
   n,x,_=e['stats'][k];return n>=3 and 10*x>=r*n
  return [len(g),score('F'),score('T'),score('P'),sum(e['eligible'] for e in g),sum(e['eligible'] and meets(e,'F',7) for e in g),sum(e['eligible'] and meets(e,'T',6) for e in g),sum(e['tight'] for e in g),sum(e['base'] for e in g)]
 for k in ['derived','saved','new']:
  g=[e for e in rows if e['valid'] and (e['new'] if k=='new' else e['kind']==k)]
  emit('gate_'+k,receipt(g))
  emit('type_'+k,{m:receipt([e for e in g if e['mode']==m]) for m in set(e['mode'] for e in g)})
def main():
 rows=read_rows()
 for e in rows:
  e['wide2']=[p+t for p in e['pairs'][2:] for t in e['t'] if t not in p] if e['valid'] else []
 signal_audit(rows)
 seq=timing(rows,'tight');timing(rows,'base')
 for mode in ['narrow','wide','pairs']:captest(rows,mode,seq)
 emit('done',True)
if __name__=='__main__':main()
