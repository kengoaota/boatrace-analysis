"""Test the pre-existing rules without refitting after the 15:08 data freeze."""
from axis_trend_verify_20261227 import *
import sys
def main():
 old=json.loads(gzip.decompress(Path('original.gz').read_bytes()))
 now=json.loads(gzip.decompress(Path('trend.json.gz').read_bytes()))
 cutoff=max(e['decision'] for e in old)
 assert all(e['day']=='2026-12-27' for e in now)
 prev={e['k']:e for e in old if e['day']=='2026-12-27'}
 changes=Counter()
 for e in now:
  if e['k'] in prev:
   for k in ['t','ax','pairs','w','pay','pay2','base','tight']:
    changes[k]+=int(prev[e['k']][k]!=e[k])
 combined=[e for e in old if e['day']<'2026-12-27']+now
 Path('facts.json.gz').write_bytes(gzip.compress(json.dumps(combined).encode(),mtime=0))
 rows=init(prepare());extra(rows);prepare5(rows)
 emit('roll',[len(combined),len(now),len(prev),dict(changes)])
 hold=[e for e in rows if e['decision']>cutoff]
 ids=set((e['day'],e['k']) for e in hold)
 assert not ids.intersection((e['day'],e['k']) for e in old)
 emit('hold_counts',[len(hold),sum(e['valid'] for e in hold),sum(e['kind']=='saved' and bool(e['t']) for e in hold),dict(Counter(e['mode'] for e in hold))])
 def compare(g):
  z=defaultdict(list)
  for e in g:
   if not e['pairs']:continue
   current=settle(e,e['pairs']);fix=reserve(e,2,'ability') if e['sub']=='fallback' else current
   z['2old'].append(current);z['2new'].append(fix)
   if not e['t']:continue
   src=buy(e,third=2,start=0)
   alt=settle(e,allocation(e,'fair',src[2]//100,'balance')) if e['sub']=='fallback' else src
   assert src[2]==alt[2]
   z['3old'].append(src);z['3new'].append(alt)
  return {k:summary(v) for k,v in z.items()}
 for name,g in [('hold',hold),('total',rows),('today',now and [e for e in rows if e['day']=='2026-12-27']),('affected',[e for e in rows if e['sub']=='fallback'])]:
  emit('cost_'+name,compare(g))
 emit('byvenue',{v:compare([e for e in hold if e['v']==v]) for v in sorted(set(e['v'] for e in hold))})
 for tag in ['hold','all']:
  bags=defaultdict(list);seen={}
  for e in rows:
   if not e['valid'] or not e['eligible']:continue
   key=e['day'],e['v'];num=int(e['k'][3:])
   if e['tight'] and key not in seen:seen[key]=num
   if tag=='hold' and (e['day'],e['k']) not in ids:continue
   f,b,t=[e['stats'][k][2] for k in 'FET']
   for key2,ok in {'any':True,'tight':e['tight'],'base':e['base'],'window':key in seen and num<=seen[key]+1,'open':key in seen,'bothUp':f>0 and t>0,'bothDown':f<0 and t<0}.items():
    if ok:bags[key2].append(e)
  emit('gates_'+tag,{k:[len(g),assess(g),assess([e for e in g if e['kind']=='saved'])] for k,g in bags.items()})
 for k in ['F','E','T']:emit('trend_'+k,[matched(rows,k,n) for n in [2,3,4]])
 emit('done',True)
if __name__=='__main__':main()
