"""Research-only replay, as of seven minutes to post. No bet execution.
Pre-existing 8.0 and 10.0 caps, fixed threshold tests, and venue-day checks.
"""
from axis_stops_caps_20261227 import *
import statistics
REF='87c8dd4aa093cd79773e7a32adabb5c6055910f8'
def above(e,k,level,nmin=3):
 n,h,_=e['stats'][k]
 return n>=nmin and 10*h>=level*n

def messages(e):
 f=above(e,'F',6);x=above(e,'E',6);t=above(e,'T',5)
 ok=min(e['stats'][k][0] for k in 'FET')>=3
 assert ok==e['eligible'] and e['base']==(f and t)
 # No published history: no signal, never turn a missing prediction into a miss.
 if not ok:return {}
 votes=int(f)+int(x)+int(t)
 return {'F':f,'E':x,'T':t,'FT':f and t,'FE':f and x,'ET':x and t,
         'two':votes>=2,'all3':votes==3,'tight':e['tight'],'tightE':e['tight'] and x,
         'none':votes==0,'one':votes==1,'exact2':votes==2,'weak':votes<2,
         'FnotE':f and not x,'FTnotE':f and t and not x,
         'anchor':above(e,'F',7),'third':above(e,'T',6)}

def assign(e):
 # Use only decision-time features here, without race outcome or final price.
 ts=e['narrow'];sig=e['signal'];price=min(e['od3'].values()) if e['od3'] else None
 e['band']='missing' if price is None else 'low' if price<=8 else 'mid' if price<30 else 'high'
 for n in [8,10]:e['p'+str(n)]=ts[:1] if price and price<=n else ts
 e['flat']=ts[:1]
 b=e['p8'];e['low']=e['band']=='low'
 for k in ['F','E','T','FT','all3','two','tight']:
  e['down'+k]=b[:1] if sig and not sig[k] else b
  e['reopen'+k]=ts if sig.get(k) else b
 if sig:
  votes=sum(sig[k] for k in 'FET')
  e['graded']=b[:(1 if votes==0 else 2 if votes==1 else 3)]
 else:e['graded']=b
 # Equal number of tickets: only replace combinations when the order changes.
 def rate(k):
  n,h,_=e['stats'][k];return (h+2)/(n+4)
 def rank(z):
  if not sig or not e['ax']:return 0
  fixed,away=e['ax']
  return ((2*rate('F')-1)*sum(v in z for v in fixed)
          +(2*rate('E')-1)*sum(v not in z for v in away)
          +(2*rate('T')-1)*(z[2]==e['t'][0]))
 e['reorder']=sorted(ts,key=rank,reverse=True)[:len(b)]
 e['rank3']=sorted(e['both'],key=rank,reverse=True)[:len(b)]
 e['oneMore']=(b+[z for z in e['both'] if z not in b][:1]) if sig.get('two') and e['band'] in ['mid','high'] else b
 e['expand']=e['both'] if sig.get('two') and e['band'] in ['mid','high'] else b
 for k in ['rank3','reorder']:assert len(e[k])==len(b)
def dataset():
 rows=read_rows()
 diff=subprocess.check_output(['git','-C','live-snapshot','diff','--name-status','--no-renames',REF,'HEAD','--','live/'+DAY+'/results/'],text=True)
 files=[s.split('\t') for s in diff.splitlines() if s]
 fresh={Path(p).stem for op,p in files if op=='A'}
 for e in rows:
  e['new']=e['day']==DAY and e['k'] in fresh
  e['signal']=messages(e)
  e['both']=[p+t for p in e['pairs'][2:] for t in e['t'] if t not in p] if e['valid'] else []
  if e['narrow']:assign(e)
 g=[e for e in rows if e['narrow']]
 past=[e for e in g if not e['new']]
 prev=summ(past,'p8')
 emit('integrity',[len(rows),len(rows)-sum(e['new'] for e in rows),prev,dict(Counter(op for op,p in files)),summ(past,'p10')])
 assert len(rows)-sum(e['new'] for e in rows)==4173 and prev[:6]==[2435,141,5.79,480000,507980,27980]
 assert not any(e['new'] and e['decision']+420<=datetime.fromisoformat('2026-12-27T19:04:00+09:00').timestamp() for e in rows)
 emit('delta',[[e['k'],datetime.fromtimestamp(e['decision']+420,JP).strftime('%H:%M'),e['signal'],e.get('band'),e.get('p8'),e['w'],e['pay']] for e in rows if e['new']])
 emit('universe',[len(rows),sum(e['valid'] for e in rows),len(g),sum(e['eligible'] for e in g),dict(Counter(e['band'] for e in g)),len(set(e['v'] for e in g)),len(set(e['day'] for e in g)),sum(e['saved'] for e in g)])
 return rows,g
def score(g,methods):
 return {m:summ(g,m) for m in methods.split()}
def split(g):
 return {'all':g,'early':[e for e in g if e['fold']=='early'],'late':[e for e in g if e['fold']=='late'],'saved':[e for e in g if e['saved']],'old':[e for e in g if not e['saved']],'new':[e for e in g if e['new']]}
def stability(g,m):
 byday=defaultdict(int);byvenue=defaultdict(int)
 vals=[]
 for e in g:
  x=settle(e,e[m])
  if not x:continue
  byday[e['day']]+=x[3]-x[2];byvenue[e['v']]+=x[3]-x[2];vals.append(x)
 if not vals:return []
 s=summary(vals)
 def stat(d,i):
  best=max(d,key=d.get)
  return [sum(x>0 for x in d.values()),len(d),best,d[best],summary([v for v in vals if v[i]!=best])[6]]
 return [stat(byday,0),stat(byvenue,1),compare(g,m)]
def basic(g):
 keys='narrow flat p8 p10 downF downE downT downFT downall3 downtwo downtight graded reopenF reopenE reopenT reopenFT reopenall3 reopentwo reopentight reorder rank3 oneMore expand'
 for k,z in split(g).items():emit('score_'+k,score(z,keys))
 for k in ['low','mid','high','missing']:
  z=[e for e in g if e['band']==k]
  emit('band_'+k,score(z,'narrow flat p8 downFT downtwo reopentwo rank3'))
 emit('change',{m:[sum(e['p8']!=e[m] for e in g),compare(g,'p8',m)] for m in 'downF downE downT downFT downtwo graded reopentwo reopenFT rank3 expand'.split()})
 emit('stable',{m:stability(g,m) for m in ['narrow','p8','p10','downtwo','downFT','graded','reopentwo','rank3']})
def triggers(rows,g):
 tests=['F','E','T','FT','FE','ET','two','all3','tight','tightE','none','one','exact2','weak','FnotE','FTnotE','anchor','third']
 bags=defaultdict(list)
 for e in g:
  sig=e['signal'];bags['ready' if sig else 'unready'].append(e)
  for name in tests:
   if sig.get(name):bags[name].append(e)
 for name in tests:
  group=bags[name]
  emit('sig_'+name,{'all':score(group,'p8 narrow p10 flat both'),'phase':{k:summ(v,'p8') for k,v in split(group).items() if k!='all'}})
 for key in ['ready','unready']:
  emit('sig_'+key,score(bags[key],'p8 narrow p10'))
 for name in ['FT','two','all3','tight','tightE']:
  first={};series=defaultdict(list)
  for e in rows:
   if not e['valid'] or not e['signal']:continue
   k=e['key']
   if e['signal'][name]:first.setdefault(k,e['num'])
   if k not in first or not e['narrow']:continue
   i=e['num']-first[k]
   series['open'].append(e)
   if i<=1:series['first2'].append(e)
   if i==0:series['first'].append(e)
   if i==1:series['next'].append(e)
   if i>=2:series['rest'].append(e)
  emit('timing_'+name,{k:[summ(series[k],m) for m in ['narrow','p8','p10']]+[summ([e for e in series[k] if e['saved']],'p8')] for k in ['first','next','first2','rest','open']})
 for k in ['two','all3','FT','tight','FTnotE','exact2','none']:
  emit('stable_'+k,stability(bags[k],'p8'))
 for tag,part in [('all',g),('saved',[e for e in g if e['saved']])]:
  out={}
  for k in ['F','E','T','two','all3','FT','weak']:
   z=[e for e in part if e['signal'].get(k)]
   out[k]=[len(z)]
   for m in ['F','E','T','T1','P']:
    y=[e['score'][m] for e in z if m in e['score']]
    out[k].append([sum(y),len(y),round(100*sum(y)/len(y),2) if y else None])
  emit('next_'+tag,out)
def invert(e,ft=6,et=6,tt=5,minimum=3):
 ok=min(e['stats'][k][0] for k in 'FET')>=minimum
 if not ok:return None
 return (above(e,'F',ft,minimum),above(e,'E',et,minimum),above(e,'T',tt,minimum))
def flexible(e,fet,cap):
 if fet is None:return cap
 f,x,t=fet
 return cap[:min(3,1+int(f)+int(not x)+int(t))]
def policies(e):
 b=e['p8'];sig=e['signal']
 e['rev']=flexible(e,invert(e),b)
 e['rev10']=flexible(e,invert(e),e['p10'])
 e['revNC']=flexible(e,invert(e),e['narrow'])
 e['revPrice']=e['rev'] if e['od3'] else b
 e['highE']=b[:1] if sig.get('E') else b
 e['weakET']=b[:1] if sig.get('E') and not sig['T'] else b
 e['weakEF']=b[:1] if sig.get('E') and not sig['F'] else b
 e['notFT']=b[:1] if sig.get('E') and not sig['FT'] else b
 e['revTwo']=b[:1] if sig and (sig['F']+sig['T']+int(not sig['E'])<2) else b
 e['keepT']=b if not sig or sig['T'] else b[:2]
 e['omit']=b[1:];e['second']=b[1:2];e['last']=b[2:3]
 e['low8']=e['narrow'][1:] if e['low'] else []
 e['mark']=''.join('1' if sig[k] else '0' for k in 'FET') if sig else 'na'

def rolling(g):
 # At midnight JST, for each F/E/T cell, learn whether previously added tickets
 # paid for themselves, with a separate stress run limiting training payouts.
 counts=defaultdict(lambda:[0,0,0]);settled=[];day=None
 for e in g:
  if e['day']!=day:
   day=e['day'];when=datetime.fromisoformat(day+'T00:00:00+09:00').timestamp()
   later=[]
   for p in settled:
    if not p['settled'] or p['settled']>when:later.append(p);continue
    assert p['day']<day
    b=settle(p,p['omit'])
    if b:
     c=counts[p['mark']];c[0]+=b[2];c[1]+=b[3];c[2]+=min(b[3],5000)
   settled=later
  c=counts[e['mark']]
  for j,m in [(1,'roll'),(2,'roll50')]:
   e[m]=e['p8'][:1] if e['signal'] and c[0]>=3000 and c[j]<c[0] else e['p8']
  settled.append(e)
def extra_analysis(g):
 for e in g:policies(e)
 rolling(g)
 methods='p8 downT graded highE weakET weakEF notFT revTwo keepT rev rev10 revNC revPrice roll roll50'
 for k,z in split(g).items():emit('more_'+k,score(z,methods))
 emit('levels',{k:score([e for e in g if e['mark']==k],'p8 flat omit second last') for k in sorted(set(e['mark'] for e in g))})
 emit('added',{k:score([e for e in g if rule(e)],'flat omit second last') for k,rule in [('all',lambda e:True),('Tlow',lambda e:e['signal'] and not e['signal']['T']),('Thigh',lambda e:e['signal'].get('T')),('Elow',lambda e:e['signal'] and not e['signal']['E']),('Ehigh',lambda e:e['signal'].get('E')),('Fhigh',lambda e:e['signal'].get('F')),('Flow',lambda e:e['signal'] and not e['signal']['F'])]})
 opts=['downT','graded','highE','weakET','weakEF','notFT','revTwo','rev','roll','roll50']
 emit('stable2',{k:stability(g,k) for k in opts})
 emit('changes2',{k:[sum(e[k]!=e['p8'] for e in g),compare(g,'p8',k)] for k in opts})
 for name,z in [('noOdds',[e for e in g if not e['od3']]),('odds',[e for e in g if e['od3']]),('ready',[e for e in g if e['eligible']]),('readySaved',[e for e in g if e['eligible'] and e['saved']]),('before',[e for e in g if not e['new']])]:
  emit('check_'+name,score(z,methods))
 for k in ['v','day']:
  emit('split_'+k,{v:score([e for e in g if e[k]==v],'p8 downT graded highE weakET rev roll roll50') for v in sorted(set(e[k] for e in g))})
 # Sensitivity, moving one parameter at a time around the same specification.
 sense={}
 for setting in [(6,6,5,3),(5,6,5,3),(7,6,5,3),(6,5,5,3),(6,7,5,3),(6,6,4,3),(6,6,6,3),(6,6,5,4),(6,6,5,5)]:
  for e in g:
   f=invert(e,*setting)
   e['trial']=flexible(e,f,e['p8'])
   e['trialT']=e['p8'][:1] if f and not f[2] else e['p8']
  sense[''.join(map(str,setting))]=[score(z,'trial trialT') for k,z in split(g).items() if k in ['all','early','late']]
 emit('sensitivity',sense)
def matched_null(g,method):
 # Shuffle number retained within day, cap, odds availability and history status.
 # Restrict to comparable bets. Keeps total per-race universe and day outlay.
 groups=defaultdict(list)
 for e in g:
  assert e['p8'][:len(e[method])]==e[method]
  if e['signal'] and len(e['p8'])>1:
   groups[(e['day'],len(e['p8']),e['band'],e['kind'])].append(e)
 blocks=[];n=risk=observed=0;ex=0
 for z in groups.values():
  size=[len(e[method]) for e in z]
  if len(set(size))<=1:continue
  winners=[(i,e['p8'].index(e['w'])+1,e['pay']) for i,e in enumerate(z) if e['w'] in e['p8']]
  n+=len(z);risk+=100*sum(size)
  observed+=sum(pay for i,pos,pay in winners if size[i]>=pos)
  ex+=sum(pay*sum(s>=pos for s in size)/len(size) for i,pos,pay in winners)
  if winners:blocks.append((size,winners))
 sims=[];rnd=random.Random(804)
 for _ in range(3000):
  pay=0
  for b,w in blocks:
   draws=rnd.sample(b,len(w))
   pay+=sum(cash for pick,(i,pos,cash) in zip(draws,w) if pick>=pos)
  sims.append(pay)
 return [n,risk,observed,round(ex),round(observed-ex),quant(sims),sum(m>=observed for m in sims)]
def comparison(g):
 emit('null',{k:matched_null(g,k) for k in ['downT','graded','highE','weakET','rev','roll','roll50']})
 for m in ['downT','graded','rev','weakET','roll50']:
  z=[e for e in g if e['p8']!=e[m]]
  emit('cut_'+m,{name:[summ(v,'p8'),summ(v,m)] for name,v in split(z).items()})
 emit('stage2',True)

def majority(e,criteria,mask='101',limit=None):
 b=e['p8']
 if criteria is None:return b
 n=sum(x==bool(int(d)) for x,d in zip(criteria,mask))
 return b[:limit] if n>=2 else b[:1]
def conditional(g):
 # At 00:00 JST choose independently for each axis the side with the higher
 # historical return on additional points. Never access same-day outcomes.
 # If any side has <30 points, retain the prior eight-odds policy.
 past=[];d='';book=defaultdict(lambda:[0,0,0]);trace={}
 for e in g:
  if d!=e['day']:
   d=e['day'];tm=datetime.fromisoformat(d+'T00:00:00+09:00').timestamp()
   rest=[]
   for p in past:
    if not p['settled'] or p['settled']>tm:rest.append(p);continue
    assert p['day']<d
    x=settle(p,p['omit'])
    if x and p['eligible']:
     for k in 'FET':
      a=book[k,p['signal'][k]];a[0]+=x[2];a[1]+=x[3];a[2]+=min(x[3],5000)
   past=rest
   ok=min(book[k,b][0] for k in 'FET' for b in [False,True])>=3000
   def mask(i):
    if not ok:return None
    def fav(k):
     a=book[k,True];b=book[k,False];return '1' if a[i]*b[0]>=a[0]*b[i] else '0'
    return ''.join(fav(k) for k in 'FET')
   trace[d]=[mask(1),mask(2)]
  for i,k in enumerate(['learn','robust']):
   v=trace[d][i]
   e[k]=majority(e,invert(e),v) if v else e['p8']
  e['learned']=bool(trace[d][0])
  past.append(e)
 emit('choices',trace)
def paired(g,ref,model,unit='day'):
 pairs=defaultdict(lambda:[0,0,0,0])
 for e in g:
  for i,k in [(0,ref),(2,model)]:
   a=settle(e,e[k]);v=pairs[e[unit]];v[i]+=a[2];v[i+1]+=a[3]
 w=list(pairs.values());rng=random.Random(847);s=[];r=[]
 for _ in range(4000):
  a,b,c,d=map(sum,zip(*rng.choices(w,k=len(w))))
  s.append((d-c)-(b-a));r.append((d/c-b/a)*100)
 changes=[(d-c)-(b-a) for a,b,c,d in w]
 return [len(w),sum(x>0 for x in changes),sum(x==0 for x in changes),sum(changes),quant(s),quant(r)]
def stress(rows,g):
 for e in g:
  policies(e)
  assert e['revTwo']==majority(e,invert(e))
  e['short2']=majority(e,invert(e),limit=2)
  e['nohistory2']=e['revTwo'] if e['eligible'] else e['p8'][:2]
  e['rev2price']=e['revTwo'] if e['od3'] else e['p8']
  e['rev2known']=e['revTwo'] if e['ax'] else e['p8']
  e['rev2opposite']=majority(e,invert(e),'010')
  e['votestotal']=sum(a==bool(int(b)) for a,b in zip(invert(e),'101')) if e['eligible'] else -1
  e['twoplus']=e['revTwo'][1:]
  e['removed']=e['p8'][len(e['revTwo']):]
  assert sum(len(e[k]) for k in ['revTwo','removed'])==len(e['p8'])
 conditional(g)
 active=[e for e in g if e['learned']]
 cut=[e for e in g if e['removed']]
 support=[e for e in g if e['eligible'] and len(e['revTwo'])>=2]
 for k,z in split(cut).items():emit('removed_'+k,score(z,'p8 revTwo removed'))
 for k,z in split(support).items():emit('extra_'+k,score(z,'second last twoplus'))
 methods='p8 revTwo short2 nohistory2 rev2price rev2known rev2opposite learn robust'
 parts=split(g)
 parts.update({'active':active,'ready':[e for e in g if e['eligible']],'directReady':[e for e in g if e['saved'] and e['eligible']],'directOther':[e for e in g if e['saved'] and not e['eligible']],'readyOld':[e for e in g if not e['saved'] and e['eligible']],'before':[e for e in g if not e['new']]})
 for k,z in parts.items():emit('trial_'+k,score(z,methods))
 for k in ['v','day']:
  emit('out_'+k,{v:score([e for e in g if e[k]==v],'p8 revTwo learn robust') for v in sorted(set(e[k] for e in g))})
 emit('votes',{i:score([e for e in g if e['votestotal']==i],'p8 revTwo second last omit') for i in range(-1,4)})
 emit('stab',{m:stability(g,m) for m in ['revTwo','learn','robust','short2']})
 emit('diff',{m:[paired(g,'p8',m,unit) for unit in ['day','v']] for m in ['revTwo','learn','robust','short2']})
 emit('null3',{m:matched_null(g,m) for m in ['revTwo','learn','robust']})
 emit('extreme',{k:score([e for e in g if e['day']!='2026-12-21' and e['v']!='05'],k) for k in ['p8','revTwo']})
 sensitivity={}
 for setting in [(6,6,5,3),(5,6,5,3),(7,6,5,3),(6,5,5,3),(6,7,5,3),(6,6,4,3),(6,6,6,3),(6,6,5,4),(6,6,5,5)]:
  for e in g:e['tmp']=majority(e,invert(e,*setting))
  sensitivity[''.join(map(str,setting))]=[summ(parts[name],'tmp') for name in ['all','early','late','saved']]
 emit('neighbor',sensitivity)
 # 8 possible orientations: compare, do not refit the thresholds.
 table={}
 for mask in ('000','001','010','011','100','101','110','111'):
  for e in g:e['tmp']=majority(e,invert(e),mask)
  table[mask]=[summ(parts[name],'tmp') for name in ['all','early','late','saved']]
 emit('signs',table)
 emit('final',True)
"""Frozen rule breakdown. The archived aggregate comparisons use commits
b6d92293 (signal panels), 9ec261d0 (extra tickets), ac3c2e8d (stress).
This final entry point checks the prior signal rule against a direct-source repair.
"""
from x20_variants_20261227 import prepare,extra
from x20_equal_20261227 import allocation
def direct(rows,g):
 fields=['day','v','k','decision','settled','od2','od3','entry','ex','mode','pairs','t','w','pay','pay2']
 Path('facts.json.gz').write_bytes(gzip.compress(json.dumps([{k:r[k] for k in fields} for r in rows]).encode(),mtime=0))
 base=prepare();extra(base)
 for e,p in zip(rows,base):
  assert (e['day'],e['k'])==(p['day'],p['k'])
  if not e['narrow']:continue
  policies(e)
  e['short2']=majority(e,invert(e),limit=2)
  e['fairPair']=e['fair3']=e['short2']
  if not e['saved']:continue
  assert p['sub']=='fallback'
  t=e['t'][0];size=len(e['short2'])
  # Hold the first third-place forecast fixed. Preserve the budget when a lane conflicts.
  seq=[pair+t for pair in p['orders']['fair'][2:] if t not in pair]
  e['fairPair']=seq[:size]
  # Change the third-place forecast too, using the previously defined balanced ordering.
  e['fair3']=allocation(p,'fair',size,'balance')
  assert len(e['fair3'])==len(e['fairPair'])==size
def report_direct(rows,g):
 direct(rows,g)
 def diag(z):
  # Isolate the loss of hits at each stage. Use the actual third place only.
  tests=[lambda e:e['score']['P'],lambda e:e['w'][:2] in e['pairs'][2:],lambda e:e['score']['T'],lambda e:e['score']['T1'],lambda e:e['w'] in e['narrow'],lambda e:e['w'] in e['short2'],lambda e:e['w'] in e['fairPair'],lambda e:e['w'] in e['fair3']]
  return [len(z)]+[sum(test(e) for e in z) for test in tests]
 names='p8 revTwo short2 fairPair fair3'
 parts=split(g)
 for flag in (False,True):
  for ok in (False,True):
   key=('saved' if flag else 'derived')+('Active' if ok else 'NoHistory')
   parts[key]=[e for e in g if e['saved']==flag and e['eligible']==ok]
 parts['eligible']=[e for e in g if e['eligible']]
 parts['high']=[e for e in g if e['eligible'] and sum([e['signal']['F'],not e['signal']['E'],e['signal']['T']])>=2]
 parts['highSaved']=[e for e in parts['high'] if e['saved']]
 parts['highOld']=[e for e in parts['high'] if not e['saved']]
 parts['noOdds']=[e for e in g if not e['od3']]
 parts['odds']=[e for e in g if e['od3']]
 parts['stress']=[e for e in g if e['day']!='2026-12-21' and e['v']!='05']
 for day in sorted(set(e['day'] for e in parts['savedActive'])):parts['active'+day]=[e for e in parts['savedActive'] if e['day']==day]
 emit('funnel',{k:diag(z) for k,z in parts.items()})
 for k,z in parts.items():emit('same_'+k,score(z,names))
 for k in ['v','day']:
  emit('results_'+k,{v:score([e for e in g if e[k]==v],names) for v in sorted(set(e[k] for e in g))})
 emit('repair_ci',{m:compare(parts['savedActive'],'short2',m) for m in ['fairPair','fair3']})
 emit('equalTwo',matched_null(g,'short2'))
 emit('sizes',{k:dict(Counter(len(e['short2']) for e in parts[k])) for k in ['all','eligible','savedActive','savedNoHistory','new']})
 emit('changes',score([e for e in g if e['short2']!=e['p8']],'p8 short2'))
 emit('final',True)
if __name__=='__main__':report_direct(*dataset())
