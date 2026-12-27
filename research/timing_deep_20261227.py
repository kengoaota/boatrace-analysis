"""December virtual replay. Never uses the current result in the timing gate."""
from collections import Counter,defaultdict
from pathlib import Path
from datetime import datetime,timedelta
from itertools import permutations
from math import isfinite
import json,re,unicodedata
from axis_third_asof_timing_20261226 import read,stamp
from independent_five_exacta_20261226 import settled
D=Path("ind-snapshot")
L=Path("live-snapshot/live")
orders=[''.join(i) for i in permutations('123456',3)]
committed={}
for line in Path('changes.txt').read_text().splitlines():
 if line.startswith('@'):ts=int(line[1:])
 elif line:committed.setdefault(line,ts)
def cash(raw):
 wins={};refund=set()
 for tab in raw.get('tables',[]):
  mode=''
  for r in tab:
   c=[unicodedata.normalize('NFKC',str(x)).strip() for x in r]
   if not c:continue
   if c[0]:mode=c[0]
   if mode=='返還':refund.update(re.findall('[1-6]',''.join(c[1:] if c[0]=='返還' else c)))
   if mode=='3連単' and len(c)>=3:
    t=''.join(re.findall('[1-6]',c[1]));p=re.sub('[^0-9]','',c[2])
    if t in orders and p:wins[t]=int(p)
 return wins,refund
def get(path,cut,key):
 data=read(D/path);t=stamp(data.get('calculated_at'));when=cut-timedelta(minutes=2)
 if not t or t>when or t<cut.replace(hour=0,minute=0) or data.get('key')!=key or stamp(data.get('cutoff'))!=cut or data.get('status')!='saved' or data.get('retrospective'):return None,False
 for k in ['entry_fetched_at','exhibition_fetched_at','g_calculated_at']:
  if data.get(k) and (not stamp(data[k]) or stamp(data[k])>when):return None,False
 if str(data.get('history_through') or '')>=cut.date().isoformat():return None,False
 return data,t.timestamp()-1<=committed.get(path,0)<=when.timestamp()
def axes(a):
 if not a:return
 f=a.get('production_fixed_axis') or a.get('production_axis8') or {}
 if str(f.get('history_through') or '')>=str(a['cutoff'])[:10]:return
 v=''.join(str(i) for i in f.get('lanes',[])[:2]);e=''.join(str(i['lane']) for i in (a.get('exclusion') or {}).get('excluded',[])[:2])
 if all(re.fullmatch('[1-6]{2}',x) and len(set(x))==2 for x in [v,e]):return v,e
def ranking(g):
 if not g:return None,None,None
 q=g.get('probabilities');r=g.get('roi_ranked_boats') or g.get('ranked_boats') or []
 kind='saved'
 pairs=None
 if isinstance(q,list) and len(q)==120 and all(isfinite(x) and x>=0 for x in q) and abs(sum(q)-1)<.01:
  score=Counter();third=Counter()
  for order,x in zip(orders,q):score[order[:2]]+=x;third[order[2]]+=x
  pairs=sorted(score,key=lambda x:(-score[x],x))[:5]
  if not r:r=sorted(third,key=lambda x:(-third[x],x));kind='derived'
 r=''.join(map(str,r[:2]))
 return pairs,r if re.fullmatch('[1-6]{2}',r) and r[0]!=r[1] else None,kind

def summary(rows):
 n=len(rows);stake=sum(x['s'] for x in rows);gross=sum(x['g'] for x in rows);hits=sum(x['g']>0 for x in rows)
 return [n,hits,round(100*hits/n,2) if n else None,stake,gross,gross-stake,round(100*gross/stake,2) if stake else None,round(100*(gross-max(x['g'] for x in rows))/stake,2) if stake else None]
def paired(pool,selected):
 import random
 groups=defaultdict(lambda:[0,0,0,0])
 for x in pool:
  row=groups[x['day'],x['v']]
  row[0]+=x['s'];row[1]+=x['g']
 for x in selected:
  row=groups[x['day'],x['v']]
  row[2]+=x['s'];row[3]+=x['g']
 rng=random.Random(1227);g=list(groups.values());delta=[]
 if len(g)<2 or not selected:return None
 for _ in range(2000):
  s,p,t,q=map(sum,zip(*rng.choices(g,k=len(g))))
  if t:delta.append(100*(q/t-p/s))
 delta.sort()
 return [len(g),sum(x[2]>0 for x in g),*[round(delta[int(l*len(delta))],2) for l in (.025,.975)]]

def load():
 counts=Counter();events=[]
 for d in sorted(L.glob('2026-12-*')):
  day=d.name
  if not '2026-12-01'<=day<='2026-12-26':continue
  for k,r in read(d/'schedule.json').get('races',{}).items():
   counts['scheduled']+=1
   try:cut=datetime.fromisoformat(day+'T'+r['deadline_jst']+':00+09:00')
   except Exception:continue
   rev=cut.strftime('%H%M');file=d/'results'/(k+'.json');raw=read(file);at=stamp(raw.get('fetched_at'))
   if raw.get('status')!='confirmed' or not at or at<=cut:continue
   wins,refund=cash(raw);two=settled(file)
   if len(wins)!=1 or not two or len(two)!=1:counts['nonunique_or_missing']+=1;continue
   w=next(iter(wins));pair=tuple(map(int,w[:2]))
   if pair not in two:counts['inconsistency']+=1;continue
   counts['settled']+=1;counts['refund_flag']+=bool(refund)
   def src(folder,fn):return get(f'{day}/{folder}/{k}/{rev}/{fn}.json',cut,k)
   g,gc=src('predictions','G_independent_positions')
   x,xc=src('x20_predictions','X20_60d_venue_frozen')
   a,ac=src('axis_predictions','axis')
   ax=axes(a);xa=axes(dict(x,exclusion=x.get('exclusion24'))) if x else None
   pairs=ranking(x)[0];_,t,kind=ranking(g)
   counts['calc_axes']+=bool(ax or xa);counts['calc_third']+=bool(t);counts['calc_x']+=bool(pairs)
   if not xc:pairs=None;xa=None
   if not ac:ax=None
   if not gc:t=None
   if ax and xa:counts['axis_conflict']+=int(ax!=xa)
   counts['axis_file']+=bool(ax);counts['axis_x_only']+=bool(xa and not ax)
   ax=ax or xa
   if t:counts['third_'+kind]+=1
   counts['strict_x']+=bool(pairs)
   counts['joint']+=bool(pairs and ax and t)
   events.append(dict(day=day,v=k[:2],k=k,cut=cut,at=at,ax=ax,t=t,kind=kind,pairs=pairs,w=w,pay=wins[w],pay2=two[pair],refund=refund))
 return events,counts
def marks(e):
 w=e['w'];m={}
 if e['ax']:
  f,b=e['ax']
  m.update(F1=f[0] in w,F2=f[1] in w,F=all(z in w for z in f),E1=b[0] not in w,E2=b[1] not in w,E=all(z not in w for z in b))
 if e['t']:m.update(T=w[2] in e['t'],T1=w[2]==e['t'][0])
 if e['pairs']:m['P']=w[:2] in e['pairs']
 return m
def score(e,tickets):
 w=e['w'];z=len(tickets[0]);valid=[x for x in tickets if not set(x)&e['refund']]
 assert len(tickets)==len(set(tickets)) and all(len(set(t))==z for t in tickets)
 return dict(day=e['day'],v=e['v'],s=100*len(valid),g=(e['pay'] if z==3 else e['pay2']) if w[:z] in valid else 0)
def replay(events):
 rows=[];history=defaultdict(list)
 for e in sorted(events,key=lambda x:x['cut']):
  hist=history[e['day'],e['v']]
  prev=[p for p in hist if p['at']<=e['cut']-timedelta(minutes=2)]
  hist.append(e);e['marks']=marks(e)
  if not e['pairs']:continue
  rates={}
  for k in ('F1','F2','E1','E2','F','E','T','P','T1'):
   past=[p['marks'][k] for p in prev if k in p['marks']]
   rates[k]=[len(past),sum(past)/len(past) if past else 0]
  bets={'2':score(e,e['pairs'])}
  if e['t']:
   for n in [1,2]:
    tickets=[p+t for p in e['pairs'] for t in e['t'][:n] if t not in p]
    if tickets:bets['3'+str(n)]=score(e,tickets)
  rows.append(dict(bets=bets,r=rates,e=e))
 return rows

def rule(row,keys,n=3,levels=None):
 r=row['r']
 if not all(r[k][0]>=n for k in keys):return None
 return all(r[k][1]>=(levels or {}).get(k,.5 if k=='T' else .6) for k in keys)
rules={k:[k] for k in ['F1','F2','E1','E2','F','E','T','P']}
rules.update(FE=['F','E'],FT=['F','T'],ET=['E','T'],FET=['F','E','T'],PT=['P','T'])
def compare(rows,bet,keys,n=3,levels=None,ci=False,subset=lambda x:True):
 tests=[(x['bets'][bet],rule(x,keys,n,levels)) for x in rows if bet in x['bets'] and subset(x)]
 pool=[x for x,v in tests if v is not None];sel=[x for x,v in tests if v];fail=[x for x,v in tests if v==False]
 out=[summary(pool),summary(sel),summary(fail)]
 if ci:out.append(paired(pool,sel))
 return out
def emit(k,x):print('REP '+k+' '+json.dumps(x,separators=(',',':')),flush=True)
def main():
 events,c=load();rows=replay(events)
 emit('coverage',dict(c))
 emit('days',{d:[sum(bool(e[k]) for e in events if e['day']==d) for k in ['w','pairs','ax','t']]+[sum(e['kind']=='saved' and bool(e['t']) for e in events if e['day']==d)] for d in sorted(set(e['day'] for e in events))})
 emit('accuracy',{k:[sum(k in e['marks'] for e in events),sum(e['marks'].get(k,0) for e in events)] for k in ['P','F1','F2','F','E1','E2','E','T1','T']})
 for b in ['2','31','32']:
  emit('base'+b,summary([x['bets'][b] for x in rows if b in x['bets']]))
  emit('main'+b,{k:compare(rows,b,ks,ci=True) for k,ks in rules.items()})
  for part,func in [('early',lambda x:x['e']['day']<='2026-12-20'),('late',lambda x:x['e']['day']>'2026-12-20'),('saved',lambda x:x['e']['kind']=='saved' and x['e']['t'])]:
   emit(part+b,{k:compare(rows,b,ks,subset=func)[:2] for k,ks in rules.items()})
  emit('sensitivity'+b,{k:{str(n):compare(rows,b,ks,n)[:2] for n in [2,4,5]} for k,ks in rules.items()})
  emit('levels'+b,{k:{str(q):compare(rows,b,[k],3,{k:q})[1] for q in [.4,.5,.6,.7,.8]} for k in ['F','E','T']})
  for key in ['F','E','T','FET']:
   emit('venues'+b+key,{str(v).zfill(2):compare(rows,b,rules[key],subset=lambda x:x['e']['v']==str(v).zfill(2))[:2] for v in range(1,25)})
 emit('done',True)
if __name__=='__main__':main()
