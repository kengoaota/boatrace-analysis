"""Prospective controls. Research only. No changes to the 55% display or WATCH."""
import json,hashlib
from pathlib import Path
from collections import defaultdict
from x20_replay_cash import settle,summary
from x20_skip_control import tail
from x20_skip_model import probability,features
START='2026-12-30'
LABELS=('original55','weather65','market65','priceOnly65')

def profile():
    return json.loads(Path(__file__).with_name('x20_skip_market_fit_20261229.json').read_bytes())

def decide(card,weather,odds,source,params):
    raw=probability(source['weather'],features(card,weather))
    m=tail(odds)
    a=probability(params['daily'],[m]) if raw is not None and m is not None else None
    b=probability(params['priceOnly'],[m]) if m is not None else None
    verdict=lambda score,t:None if score is None else score>=t
    return [verdict(raw,.55),verdict(raw,.65),verdict(a,.65),verdict(b,.65)]

def matching(rows,index,name):
    eligible=[(e,f[index]) for e,f in rows if f[index] is not None]
    cells=defaultdict(list)
    lost=[]
    for e,s in eligible:
        r=settle(e,e[name])
        cells[(e['day'],e['v'],r[2])].append((s,r[2]-r[3],r[4]>0))
        if s:lost.append(r)
    matched=0.;hits=0.;movable=0
    for pool in cells.values():
        count=sum(x[0] for x in pool)
        if count<len(pool):movable+=count
        matched+=sum(x[1] for x in pool)*count/len(pool)
        hits+=sum(x[2] for x in pool)*count/len(pool)
    a=summary(lost)
    return dict(forgone=a,netChange=-a[5],matchedMean=round(matched,2),
        selectionGain=round(-a[5]-matched,2),matchedHits=round(hits,2),movable=movable)

def analyze(rows):
    result={}
    for i,name in enumerate(LABELS):
        yes=[e for e,f in rows if f[i] is True]
        known=[e for e,f in rows if f[i] is not None]
        def counts(x):return [len(x),sum(e['pay']>=3000 for e in x),sum(e['pay']>=10000 for e in x)]
        result[name]=dict(eligible=counts(known),flagged=counts(yes),
            **{m:matching(rows,i,m) for m in ('protect','pairs')})
    return result

def report(total,sources,frozen,emit):
    models=profile()
    rows=[];daily=defaultdict(list)
    for e in total:
        day=e['day']
        if day<START:continue
        obs=sources[day,e['k']]['windows'][str(e['minute'])]
        f=decide(obs.get('entry'),e['risk'],obs.get('od3'),frozen,models)
        assert f[0]=={'unknown':None,'skip':True,'normal':False}[e['risk']['status']]
        rows.append((e,f))
        daily[day].append((e,f))
    for d,g in sorted(daily.items()):
        tickets=sorted([[e['k'],e['minute'],f] for e,f in g])
        emit('skipControlHash_'+d,hashlib.sha256(json.dumps(tickets,separators=(',',':')).encode()).hexdigest())
        emit('skipControl_'+d,analyze(g))
    emit('skipControl_since_20261230',analyze(rows))
    emit('skipControl_current_since_20261230',analyze([(e,f) for e,f in rows if e['source']=='third_place_marginal_fallback']))
    from x20_rough_forward import report as rough_report
    rough_report(total,sources,emit)
