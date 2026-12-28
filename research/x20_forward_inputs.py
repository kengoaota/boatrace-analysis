"""Replay fixed as-of windows. Each process sees only its pinned Git checkout."""
from datetime import timedelta
from collections import Counter,defaultdict
import gzip,json,hashlib,math,sys
from pathlib import Path
import axis_trend_input_20261227 as feed
from x20_preflight import from_x20
from timing_deep_20261227 import committed
from datetime import datetime

from x20_replay_cash import refund_lanes
import unicodedata,re
def trio_cash(raw,w):
    prizes=set()
    for table in raw.get('tables',[]):
        for row in table:
            c=[unicodedata.normalize('NFKC',str(x)).strip() for x in row]
            if len(c)<3 or c[0]!='3連複':continue
            yen=re.sub('[^0-9]','',c[2])
            if c[1]=='不成立' and yen=='100':return 0
            if sorted(re.findall('[1-6]',c[1]))==sorted(w) and yen:prizes.add(int(yen))
    return next(iter(prizes)) if len(prizes)==1 else None

def run(part):
    times={}
    for line in Path('side.txt').read_text().splitlines():
        if line.startswith('@'):stamp=int(line[1:])
        elif line:times.setdefault(line,stamp)
    rows,c=recent(part)
    out=[];cnt=Counter();flags=Counter()
    for item in sorted(rows,key=lambda e:e['cut']):
        day=item['day'];v=item['v'];cut=item['cut'];k=item['k']
        assert day==part
        cnt[day]+=1
        r=feed.snapshot(item)
        x,t=feed.source(item,'x20_predictions','X20_60d_venue_frozen')
        partname=k+'/'+cut.strftime('%H%M')+'/'
        rel=day+'/x20_predictions/'+partname+'X20_60d_venue_frozen.json'
        aux=day+'/exacta_x20_predictions/'+partname+'exacta.json'
        xp=Path('ind-snapshot')/rel
        sa=float('inf')
        if x and aux in times and (Path('ind-snapshot')/aux).is_file():
            doc=json.loads((Path('ind-snapshot')/aux).read_bytes())
            same=doc.get('source_sha256')==hashlib.sha256(xp.read_bytes()).hexdigest()
            ok=doc.get('retrospective') is False and doc.get('key')==k and feed.stamp(doc.get('cutoff'))==cut
            picks=[z['combination'].replace('-','') for z in doc.get('ranked',[])]
            if ok and same and picks==item['pairs']:
                sa=max(times[aux],feed.stamp(doc['calculated_at']).timestamp())
            else:flags['mismatch']+=1
        settle=r['available']
        row=dict(day=day,v=v,k=k,w=item['w'],pay=item['pay'],pay2=item['pay2'],cut=cut.timestamp(),settled=settle if math.isfinite(settle) else None,kind=item['kind'],windows={})
        row['refund']=item['refund']
        row['trio']=item['trio']
        for m in (10,8,7,5,2):
            dt=cut-timedelta(minutes=m);a=dt.timestamp()
            ax=next((ax for at,ax in r['axs'] if ax and at<=a),None)
            if m in (8,5):
                primary,backup=[z if at<=a else None for at,z in r['axs']]
                key=f'axis_T{m}_'
                c[key+('primary' if primary else 'backup' if backup else 'missing')]+=1
                if primary and backup:
                    c[key+'both']+=1
                    c[key+'different_order_or_set']+=primary!=backup
                    c[key+'fixed_set_diff']+=set(primary[0])!=set(backup[0])
                    c[key+'exclude_set_diff']+=set(primary[1])!=set(backup[1])
                    c[key+'any_set_diff']+=any(set(a1)!=set(a2) for a1,a2 in zip(primary,backup))
            pairs=item['pairs'] if t<=a else None
            third=item['t'] if r['gt']<=a else None
            mode=(x.get('g_source_mode') or 'unknown') if pairs else 'missing'
            eligible=False
            if pairs and item['kind']=='saved' and mode=='third_place_marginal_fallback':
                try:
                    assert from_x20(x,k,row['cut'],committed[rel],a)==pairs
                    eligible=True
                except (ValueError,TypeError,KeyError) as ex:
                    if m==7:flags[str(ex)]+=1
            z=feed.features7(feed.L/day,k,cut,dt)
            row['windows'][m]=dict(decision=a,ax=ax,pairs=pairs,t=third,mode=mode,file=sa<=a,explicit=eligible,**z)
        out.append(row)
    print('REP input_'+part,json.dumps([dict(c),dict(cnt),dict(flags),len(out)],separators=(',',':')))
    assert c['scheduled']>0 and c['settled']==len(out)
    Path(sys.argv[2]+'.json').write_text(json.dumps(dict(c),sort_keys=True))
    data=gzip.compress(json.dumps(out,separators=(',',':'),sort_keys=True,allow_nan=False).encode(),compresslevel=3,mtime=0)
    Path(sys.argv[2]).write_bytes(data)
    print('sha256 of',part,hashlib.sha256(data).hexdigest(),len(data))

"""Seven-minute forecasts and verified input history for comparing trend vs level."""
from early_five_20261227 import L, read, stamp, cash, settled, get, axes, ranking
def recent(target):
 counts=Counter();events=[]
 for d in [L/target]:
  day=d.name
  assert (d/'schedule.json').is_file()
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
   refund=refund_lanes(raw)
   assert not set(refund).intersection(w)
   if refund:counts['refund_flag']+=1
   counts['settled']+=1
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
   events.append(dict(day=day,v=k[:2],k=k,cut=cut,at=at,ax=ax,t=t,kind=kind,pairs=pairs,w=w,pay=wins[w],pay2=two[pair],refund=refund,trio=trio_cash(raw,w)))
 return events,counts



if __name__=='__main__':run(sys.argv[1])
