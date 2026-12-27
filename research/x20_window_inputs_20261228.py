"""Replay fixed as-of windows. Each process sees only its pinned Git checkout."""
from datetime import timedelta
from collections import Counter,defaultdict
import gzip,json,hashlib,math,sys
from pathlib import Path
import axis_trend_input_20261227 as feed
from x20_preflight import from_x20
from timing_deep_20261227 import committed
from datetime import datetime

def run(part):
    times={}
    for line in Path('side.txt').read_text().splitlines():
        if line.startswith('@'):stamp=int(line[1:])
        elif line:times.setdefault(line,stamp)
    rows,c=feed.recent()
    out=[];cnt=Counter();flags=Counter()
    for item in sorted(rows,key=lambda e:e['cut']):
        day=item['day'];v=item['v'];cut=item['cut'];k=item['k']
        if (day=='2026-12-27')!=(part=='last'):continue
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
        for m in (10,8,7,5,2):
            dt=cut-timedelta(minutes=m);a=dt.timestamp()
            ax=next((ax for at,ax in r['axs'] if ax and at<=a),None)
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
    assert not c['refund_flag']
    data=gzip.compress(json.dumps(out,separators=(',',':'),sort_keys=True,allow_nan=False).encode(),compresslevel=3,mtime=0)
    Path(part+'.gz').write_bytes(data)
    print('sha256 of',part,hashlib.sha256(data).hexdigest(),len(data))
if __name__=='__main__':run(sys.argv[1])
