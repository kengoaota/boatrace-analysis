"""Read cached results only. Compare paired races without changing forecasts."""
import json
import hashlib
from collections import defaultdict
from pathlib import Path
from x20_position_market import metrics, START


def summarize(rows):
    # Paired rows are (day, race, cutoff, baseline, challenger).
    rows.sort(key=lambda x: (x[2], x[1]))
    by_venue = defaultdict(list)
    days = defaultdict(list)
    for r in rows:
        by_venue[r[1][:2]].append(r)
        days[r[0]].append(r)

    def compare(subset):
        base = metrics([r[3] for r in subset])
        new = metrics([r[4] for r in subset])
        return dict(base=base, candidate=new, gain=new['profit']-base['profit'],
                    gained_hits=sum(bool(r[4][1]) and not r[3][1] for r in subset),
                    lost_hits=sum(bool(r[3][1]) and not r[4][1] for r in subset))

    venues = {k: compare(v) for k,v in by_venue.items()}
    daily = {k: compare(v) for k,v in days.items()}
    total = compare(rows)
    exclusions = {}
    for k, v in venues.items():
        stake = total['candidate']['stake'] - v['candidate']['stake']
        if stake:
            exclusions[k] = round(100*(total['candidate']['paid']-v['candidate']['paid'])/stake, 2)
    hits = [dict(day=d,key=k,win=b[1],base_win=a[1]) for d,k,_,a,b in rows if b[1] or a[1]]
    return dict(total=total, venues=venues, daily=daily, without_venue_roi=exclusions, hit_events=hits,
                days=len(days), sample_target_reached=len(days)>=30 and len(rows)>=5000)


def run(root, write):
    target = root/'x20_paired_risk_v1.json'
    old = json.loads(target.read_text()) if target.exists() else {}
    groups = defaultdict(list)
    sources = {}
    for path in sorted(root.glob('20??-??-??/x20_position_market_cache_v1.json')):
        day = path.parent.name
        phase = 'exploration' if day < START else 'holdout'
        raw = path.read_bytes()
        sources[day] = hashlib.sha256(raw).hexdigest()
        for key, row in json.loads(raw)['records'].items():
            for band, variant in [('100_plus','position'), ('50_100','different_first'), ('50_100','form'), ('50_100','position')]:
                scores = row.get('scores',{}).get(band,{})
                if variant in scores:
                    groups[phase+'/'+band+'/'+variant].append((day,key,row['cutoff'],scores['base'],scores[variant]))
    result = dict(research_only=True, retrospective=True, production_eligible=False,
                  sources=sources, holdout_start=START, groups={k:summarize(v) for k,v in groups.items()})
    if old != result:
        write(target,result)
    return result


def selftest():
    a,b = [200,0,0,False],[200,900,0,True]
    x = summarize([('day','01-01','1',a,b),('day','02-02','2',b,a)])
    assert x['without_venue_roi']=={'01':0,'02':450}
    assert x['total']['gained_hits']==x['total']['lost_hits']==1
