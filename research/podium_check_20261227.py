"""Locked audit. Preserve 20:02 reference; show later additions separately.
Forecast-source decision flags are diagnostic; no race is deleted from main evaluation.
"""
from podium_order_20261227 import *
BASE='354f58874cc53264e53c0a6241119bb2f12471fd'
def main():
 rows,g,sample=deep_data()
 dif=subprocess.check_output(['git','-C','live-snapshot','diff','--name-status','--no-renames',BASE,'HEAD','--','live/'+DAY+'/results/'],text=True).splitlines()
 more={Path(x.split('\t')[1]).stem for x in dif if x.startswith('A\t')}
 for e in rows:e['add']=e['day']==DAY and e['k'] in more
 assert len(rows)-sum(e['add'] for e in rows)==4182
 for e in sample:
  tm=datetime.fromtimestamp(e['decision']+420,JP)
  gp=Path('ind-snapshot' if e['day']==DAY else 'prior-ind')/e['day']/'predictions'/e['k']/tm.strftime('%H%M')/'G_independent_positions.json'
  gg=json.loads(gp.read_bytes())
  e['flag']=gg.get('decision') or 'unset'
  e['lead']=(tm-datetime.fromisoformat(gg['calculated_at'])).total_seconds()/60
 for e in g:
  for m in ['fair3','mix3','trained3']:
   e['use'+m]=e[m] if e['saved'] and e['eligible'] else e['short2']
  if e['saved']:assert e['mode']=='third_place_marginal_fallback'
 now=[e for e in sample if e['eligible'] and e['narrow']]
 prev=[e for e in now if not e['add']]
 check=[e for e in g if not e['add']]
 assert summ(check,'usemix3')[:6]==[2444,154,6.3,401700,473290,71590]
 assert summ(prev,'reverse2')[:6]==[208,113,54.33,104000,117410,13410]
 emit('more_results',[[e['k'],datetime.fromtimestamp(e['decision']+420,JP).strftime('%H:%M'),e['mode'],e['eligible']] for e in rows if e['add']])
 emit('stamp',[len(rows),len(g),len(sample),len(now),dict(Counter(e['flag'] for e in prev)),quant([e['lead'] for e in prev])])
 a2='pairs reverse2 dir2 group2 marketgrp2 trained2'
 a3='short2 mix3 fair3 trained3 reverse3'
 z=[e for e in sample if not e['add']]
 emit('allstatus',{tag:score([e for e in z if e['flag']==tag],a2) for tag in sorted(set(e['flag'] for e in z))})
 for tag,v in [('skip',[e for e in prev if e['flag']=='skip']),('other',[e for e in prev if e['flag']!='skip']),('early',[e for e in prev if e['day']<DAY]),('today',[e for e in prev if e['day']==DAY]),('active',prev),('extra',[e for e in now if e['add']]),('updated',now)]:
  emit('flag_'+tag,score(v,a2+' '+a3))
 emit('total',score(g,'short2 usemix3 usefair3 usetrained3'))
 emit('fixed',score(check,'short2 usemix3 usefair3 usetrained3'))
 emit('stability',{k:stability(check,k) for k in ['short2','usemix3','usefair3','usetrained3']})
 for k in ['day','v']:
  emit('whole_'+k,{v:score([e for e in check if e[k]==v],'short2 usemix3 usefair3 usetrained3') for v in sorted(set(e[k] for e in check))})
 emit('complete',True)
if __name__=='__main__':main()
