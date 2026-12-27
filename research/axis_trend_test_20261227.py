"""Time-ordered trigger/entry/exit replay and out-of-period method choice."""
from axis_trend_20261227 import *
from x20_variants_20261227 import extra
from x20_equal_20261227 import reserve
from itertools import combinations
METHODS=('odds','athlete','motor','display','venue')
def summarise(group):
 return {k:summary([z for e,z in group if test(e)]) for k,test in [('all',lambda e:True),('early',lambda e:e['fold']=='early'),('late',lambda e:e['fold']=='late'),('direct',lambda e:e['kind']=='saved' and e['t']),('fresh',lambda e:e['fresh'])]}
def candidates(e):
 q2,q3=prices(e['od2'],e['od3'])
 opts={k:e['pred'][k] for k in METHODS[1:] if k in e['pred']}
 if q2:opts['odds']=order(q2)[:5]
 return opts
def prepare5(rows):
 for e in rows:
  opts=candidates(e)
  e['five']=opts
  if len(opts)==5:
   votes=Counter(p for l in opts.values() for p in l)
   e['overlap']=sum(len(set(a)&set(b)) for a,b in combinations(opts.values(),2))/50
   e['vote']=sorted(votes,key=lambda p:(-votes[p],-sum(5-x.index(p) for x in opts.values() if p in x),p))[:5]
   e['unique']=len(votes)
def first_and_stop(rows):
 bags=defaultdict(list);state=defaultdict(dict)
 for e in rows:
  if not e['valid']:continue
  day=e['day'];v=e['v'];s=state[day,v];num=int(e['k'][-2:])
  one=buy(e);two=buy(e,third=2)
  flags={'any':True}
  prior=e['prior'];m=e['stats']
  # The 1R-3R condition requires all three named results and predictions.
  first=[p['score'] for p in prior if int(p['k'][-2:])<=3 and 'F' in p['score'] and 'T' in p['score']]
  flags['first3_all']=len(first)==3
  flags['first3_2of3']=len(first)==3 and min(sum(p[x] for p in first) for x in 'FT')>=2
  flags['first3_3and2']=len(first)==3 and sum(p['F'] for p in first)==3 and sum(p['T'] for p in first)>=2
  flags['first3_other']=len(first)==3 and not flags['first3_2of3']
  for gate in ['base','tight']:
   if e[gate] and gate not in s:s[gate]=[num,0,False,0]
   if gate not in s:continue
   z=s[gate];flags[gate]=e[gate];flags[gate+'_open']=True
   flags[gate+'_next']=num>z[0]
   flags[gate+'_one_more']=num<=z[0]+1
   flags[gate+'_four']=num<=z[0]+3
   if e[gate]:z[1]=0
   else:z[1]+=1
   if z[1]>=2:z[2]=True
   flags[gate+'_stop2']=not z[2]
   flags[gate+'_avoid_down']=not (m['F'][2]<0 or m['T'][2]<0)
   flags[gate+'_fall']=m['F'][2]<0 or m['T'][2]<0
   flags[gate+'_hold2']=z[1]<2
   flags[gate+'_persist']=e[gate] and z[3]>=1
   z[3]=z[3]+1 if e[gate] else 0
  for k,active in flags.items():
   if active:
    bags[k].append((e,one))
    if k in ['base_open','tight_open','first3_3and2','tight','base','first3_2of3']:
     bags[k+'two'].append((e,two))
     bags[k+'variable'].append((e,two if e['tight'] else one))
 for k,v in bags.items():emit('trigger_'+k,summarise(v))
def method_eval(rows):
 # Use the entire race population for each method when that method exists.
 complete=[e for e in rows if len(e['five'])==5]
 for label,g in [('complete',complete),('low',[e for e in complete if e['overlap']<.50]),('high',[e for e in complete if e['overlap']>=.50])]:
  emit('common_'+label,{m:summarise([(e,settle(e,e['vote'] if m=='vote' else e['five'][m])) for e in g]) for m in METHODS+('vote',)})
  emit('linked_'+label,{m:summarise([(e,buy(e,e['vote'] if m=='vote' else e['five'][m])) for e in g if e['t']]) for m in METHODS+('vote',)})
 # No day-of outcomes enter scoring. Shrink venue averages to the national record.
 available=[];cur=[];day='';overall=defaultdict(Counter);local=defaultdict(Counter);bags=defaultdict(list)
 for e in rows:
  if day!=e['day']:
   day=e['day'];available.extend(cur);cur=[];available.sort(key=lambda x:x['settled'],reverse=True)
  while available and available[-1]['settled']<=e['decision']:
   f=available.pop()
   for k,pp in f['five'].items():
    payoff=settle(f,pp)[3]
    for a in [overall[k],local[f['v'],k]]:
     a['n']+=1;a['h']+=int(payoff>0);a['r']+=min(payoff,3000)/500
  if e['settled']:cur.append(e)
  opt=e['five']
  if not opt:continue
  def utility(k,venue=True):
   a=overall[k];b=local[e['v'],k]
   prior=(a['h']+a['r']+70)/(a['n']+50)
   return (b['h']+b['r']+50*prior)/(b['n']+50) if venue else prior
  selected=max(opt,key=utility);national=max(opt,key=lambda k:utility(k,False))
  votes=Counter(i for p in opt.values() for i in p)
  combo=sorted(votes,key=lambda i:(-votes[i],-sum(5-p.index(i) for p in opt.values() if i in p),i))
  for key,pp in [('local',opt[selected]),('national',opt[national]),('vote',combo[:5]),('static',e['orders']['second'][:5]),('variable',combo[:3] if votes[combo[2]]>=.8*len(opt) else combo[:5])]:
   z=settle(e,pp);bags[key].append((e,z))
   if len(opt)==5:bags['matched_'+key].append((e,z))
 for k,g in bags.items():emit('policy_'+k,summarise(g))

def fallback(rows):
 for name,g in [('fallback',[e for e in rows if e['sub']=='fallback']),('direct',[e for e in rows if e['valid'] and e['kind']=='saved']),('new',[e for e in rows if e['valid'] and e['fresh']]),('derived',[e for e in rows if e['valid'] and e['kind']=='derived'])]:
  v=defaultdict(list);marks=Counter()
  for e in g:
   pp=e['pairs'];first=e['orders']['fair'][:3];fixed=list(dict.fromkeys(first+e['orders']['ability']))[:5]
   v['old'].append(settle(e,pp));v['first'].append(settle(e,fixed))
   assert v['first'][-1]==reserve(e,2,'ability')
   if not e['t']:continue
   for k in [1,2]:
    v['old3_'+str(k)].append(buy(e,pp,k))
    v['fix3_'+str(k)].append(buy(e,fixed,k))
   marks['n']+=1;marks['third']+=int(e['w'][2] in e['t'])
   marks['t1']+=int(e['w'][2]==e['t'][0]);marks['eligible']+=int(e['eligible']);marks['tight']+=int(e['tight'])
   if e['ax'] and e['xaxis']:
    marks['both_axis']+=1;marks['fixed_conflict']+=int(set(e['ax'][0])!=set(e['xaxis'][0]))
  emit('compare_'+name,[dict(marks),{k:summary(z) for k,z in v.items()}])
def main():
 rows=init(prepare());extra(rows);prepare5(rows)
 first_and_stop(rows);method_eval(rows);fallback(rows)
 emit('done',True)
if __name__=='__main__':main()
