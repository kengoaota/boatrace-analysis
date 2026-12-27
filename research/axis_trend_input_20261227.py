"""Seven-minute forecasts and verified input history for comparing trend vs level."""
from early_five_20261227 import *
def recent():
 counts=Counter();events=[]
 for d in sorted(L.glob('2026-12-*')):
  day=d.name
  if not '2026-12-01'<=day<='2026-12-27':continue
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


import gzip,itertools

def features7(root,key,cut,at):
    rev=cut.strftime("%H%M")
    def asof(p):
        return read(p) if 0<live_ts.get(str(p.relative_to('live-snapshot')),0)<=at.timestamp() else {}
    recs=[asof(p) for p in sorted((root/"timed"/key).glob(rev+"-*.json"))]
    pages=[r.get("pages",{}) for r in recs if ts(r.get("deadline"))==cut]
    entry=[asof(root/f/(key+".json")) for f in ("morning_entries","recovery_entries")]+[p.get("racelist",{}) for p in pages]
    exhibit=[asof(p).get("pages",{}).get("beforeinfo",{}) for p in (root/"exhibition_live"/key).glob("*.json")]+[p.get("beforeinfo",{}) for p in pages]
    def latest(ps,parser):
        for x in sorted((x for x in ps if valid(x,cut,at)),key=lambda x:ts(x["fetched_at"]),reverse=True):
            d=parser(x)
            if d:return d
        return None
    e=latest(entry,entry_features);x=latest(exhibit,ex_features)

    def prices(page,size,digits):
        if not valid(page,cut,at):return {}
        try:
            f=stamp(page['fetched_at']);pub=stamp(page['publisher_at'])
            if not (840<=(cut-f).total_seconds()<=960 and 840<=(cut-pub).total_seconds()<=1020 and pub<=f):return {}
            book={k.replace('-',''):float(v) for k,v in page['odds'].items()}
            if set(book)!={''.join(o) for o in itertools.permutations('123456',digits)} or len(book)!=size or any(not math.isfinite(v) or v<1 for v in book.values()):return {}
            return book
        except (TypeError,ValueError,KeyError):return {}
    pages15=asof(root/'timed'/key/(rev+'-15.json')).get('pages',{})
    return dict(entry=e,ex=x,od2=prices(pages15.get('odds2tf',{}).get('exacta',{}),30,2),od3=prices(pages15.get('odds3t',{}),120,3))
def main():
 ev,c=recent();rows=[];hist=defaultdict(list)
 for e in sorted(ev,key=lambda x:x['cut']):
  now=e['cut']-timedelta(minutes=7);r=snapshot(e)
  x,xt=source(e,'x20_predictions','X20_60d_venue_frozen')
  ax=next((ax for at,ax in r['axs'] if ax and at<=now.timestamp()),None)
  e=dict(e,pairs=e['pairs'] if xt<=now.timestamp() else None,t=e['t'] if r['gt']<=now.timestamp() else None,ax=ax)
  h=hist[e['day'],e['v']];z=[m for at,m in h if at<=now.timestamp()]
  h.append((r['available'],marks(e)))
  f=[a['F'] for a in z if 'F' in a];t=[a['T'] for a in z if 'T' in a]
  eligible=min(len(f),len(t))>=3
  tight=eligible and sum(f)*10>=7*len(f) and sum(t)*10>=6*len(t)
  base=eligible and sum(f)*10>=6*len(f) and sum(t)*2>=len(t)
  features=features7(L/e['day'],e['k'],e['cut'],now)
  row={key:e[key] for key in ('day','k','v','pairs','t','kind','w','pay','pay2')}
  row.update(features,mode=(x.get('g_source_mode') or 'unknown') if e['pairs'] else 'missing',decision=now.timestamp(),settled=r['available'] if math.isfinite(r['available']) else None,eligible=eligible,base=base,tight=tight)
  row['ax']=ax
  row['xaxis']=r['axs'][1][1] if r['axs'][1][0]<=now.timestamp() else None
  rows.append(row)
 assert not c['refund_flag']
 import subprocess
 emit('audit',[dict(c),max(e['cut'] for e in ev).isoformat(),[subprocess.check_output(['git','-C',repo,'log','-1','--format=%H/%cI'],text=True).strip() for repo in ('live-snapshot','ind-snapshot')]])
 emit('count',dict(c));emit('inputs',{k:sum(bool(e[k]) for e in rows) for k in ['entry','ex','od2','od3','pairs','t','tight']})
 emit('sources',dict(Counter(e['mode'] for e in rows)))
 Path('trend.json.gz').write_bytes(gzip.compress(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0))
 emit('done',True)
if __name__=='__main__':main()
