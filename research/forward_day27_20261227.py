"""Hold the thresholds fixed and evaluate only the completed races on Dec 27."""
from early_five_20261227 import *
import subprocess
def daily():
 counts=Counter();events=[]
 for d in sorted(L.glob('2026-12-*')):
  day=d.name
  if not day=='2026-12-27':continue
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

def evaluate():
 emit('inputs',[subprocess.check_output(['git','-C',p,'log','-1','--format=%H/%cI'],text=True).strip() for p in ('ind-snapshot','live-snapshot')])
 events,c=daily()
 emit('coverage',dict(c))
 events=[snapshot(e) for e in events]
 if events:emit('last',max(e['cut'] for e in events).isoformat())
 for minute in (7,8,5,2):
  run(events,minute)
 emit('done',True)
if __name__=='__main__':evaluate()
