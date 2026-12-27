"""Diagnostic of forecast generation regimes, no threshold selection."""
from early_five_20261227 import *
def recent():
 counts=Counter();events=[]
 for d in sorted(L.glob('2026-12-*')):
  day=d.name
  if not '2026-12-23'<=day<='2026-12-27':continue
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

def main():
 ev,c=recent()
 emit('coverage',dict(c));hist=defaultdict(list);groups=defaultdict(list)
 for e in sorted(ev,key=lambda x:x['cut']):
  r=snapshot(e);now=(r['cut']-timedelta(minutes=7)).timestamp()
  x,xt=source(e,'x20_predictions','X20_60d_venue_frozen')
  g,gt=source(e,'predictions','G_independent_positions')
  ax=next((ax for at,ax in r['axs'] if ax and at<=now),None)
  e=dict(r,pairs=e['pairs'] if xt<=now else None,t=e['t'] if gt<=now else None,ax=ax)
  h=hist[e['day'],e['v']];z=[m for at,m in h if at<=now]
  h.append((r['available'],marks(e)))
  if not e['pairs'] or not e['t']:continue
  f=[a['F'] for a in z if 'F' in a];t=[a['T'] for a in z if 'T' in a]
  eligible=min(len(f),len(t))>=3
  tight=eligible and sum(f)*10>=7*len(f) and sum(t)*10>=6*len(t)
  base=eligible and sum(f)*10>=6*len(f) and sum(t)*2>=len(t)
  market=forecast(L/e['day'],e['k'],e['cut'],Counter(),Counter(),e['cut']-timedelta(minutes=7)).get('market15')
  p=[''.join(map(str,v)) for v in market] if market else None
  twoax=[a for at,a in r['axs'] if a and at<=now]
  for k in [e['day'],x.get('g_source_mode') or 'undocumented',e['kind'],e['day']+'_'+str(x.get('g_source_mode')), 'all']:
   groups[k].append((e,p,tight,base,eligible,twoax))
 for k,rows in groups.items():
  out={'N':len(rows),'gate':[sum(z[i] for z in rows) for i in [4,3,2]],'axis':[sum(len(z[5])==2 for z in rows),sum(len(z[5])==2 and z[5][0][0]!=z[5][1][0] for z in rows),sum(len(z[5])==2 and set(z[5][0][0])!=set(z[5][1][0]) for z in rows)],'T1T2':[sum(e['w'][2] in e['t'][:n] for e,*_ in rows) for n in [1,2]]}
  for typ in ['all','paired','market']:
   row=[(e,p if typ=='market' else e['pairs']) for e,p,*_ in rows if typ=='all' or p]
   out[typ]=[detail([score(e,p) for e,p in row])]+[detail([s for e,p in row if (s:=measure(e,p,n,0))]) for n in (1,2)]
  emit(k,out)
 emit('done',True)
if __name__=='__main__':main()
