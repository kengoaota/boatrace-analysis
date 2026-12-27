"""Research only, pinned Dec 1-27. Keep the T-8 tickets, fill only gaps at T-5.
Candidates cannot see finish or payout. The replay's daily weights are unchanged.
"""
from collections import Counter, defaultdict
from datetime import datetime
from itertools import groupby
import numpy as np
import x20_windows_20261228 as w
from x20_windows_20261228 import summary, settle, score, emit, order

OLD = w.choose_challengers
FIRST = 'model warmModel sameThird samePair favorite edge consensus runner'.split()
CAPS = 'cap1 cap2 vote3 onlyStrong venueCap venuePlain'.split()
EX = 'pairs flip trained2 book5 blend5 value5'.split()
LATE = '2026-12-24'

def enrich(obs, kind, pred, d):
    OLD(obs,kind,pred,d)
    # All features come from the pre-decision snapshot. No settlement is available here.
    if not (d.get('base') or d.get('pairs')):return
    two,three=pred[1],pred[2]
    o2,o3=obs['od2'],obs['od3']
    if d['pairs']:
        lead=d['trained2']
        d['book5']=sorted(o2,key=lambda p:(o2[p],p))[:5] if o2 else lead
        d['blend5']=sorted(two,key=lambda p:(-two[p]/o2[p],p))[:5] if o2 else lead
        d['value5']=sorted(order(two)[:10],key=lambda p:(-two[p]*o2[p]**0.5,p))[:5] if o2 else lead
    if not d.get('base'):return
    ref=d.get('conditional') or d['base']
    d['ref']=ref
    first,rest=ref[0],ref[1:]
    ranked=[p for p in order(three) if p not in rest]
    model=ranked[0]
    hist=d.get('history',False)
    def match(s):return next(p for p in ranked if s(p))
    # Keep the other slots intact. A missing price leads to the original first pick.
    proposed={
        'model':model,
        'warmModel':first if hist else model,
        'sameThird':match(lambda p:p[2]==d['third']),
        'samePair':match(lambda p:p[:2]==first[:2]),
        'favorite':min(ranked,key=lambda p:(o3[p],p)) if o3 else first,
        'edge':max(ranked[:5],key=lambda p:three[p]*o3[p]**0.5) if o3 else first,
        'consensus':max(ranked,key=lambda p:three[p]/o3[p]) if o3 else first,
        'runner':ranked[1] if hist else first,
    }
    for name,p in proposed.items():
        d[name]=[p]+rest
        assert len(set(d[name]))==len(ref) and d[name][1:]==rest
    assert d['warmModel']==d['model']
    d['cap1']=ref[:1];d['cap2']=ref[:2]
    d['vote3']=ref[:1] if hist and d['vote']<3 else ref
    d['onlyStrong']=ref[:1] if not hist else ref
    d['bucket']='history' if hist else 'early'
    for i in range(3):d['slot'+str(i+1)]=ref[i:i+1]
    d['source']=obs['mode']
    d['hasPrice']=bool(o3)

def venue_plan(z):
    # 20 observations / slot / venue, only earlier days with known settlement.
    # No day or venue is skipped. Keep original tickets during warmup.
    pending=[];h=defaultdict(list)
    for day,grp in groupby(z,key=lambda e:e['day']):
        at=datetime.fromisoformat(day+'T00:00:00+09:00').timestamp()
        future=[]
        for e in pending:
            if not e['settled'] or e['settled']>at:
                future.append(e);continue
            for i,p in enumerate(e['ref'][1:],1):
                h[e['v'],i].append(e['pay'] if p==e['w'] else 0)
        pending=future
        for e in grp:
            for tag,cap in [('venueCap',5000),('venuePlain',None)]:
                keep=e['ref'][:1]
                for i,p in enumerate(e['ref'][1:],1):
                    hist=h[e['v'],i]
                    if len(hist)<20 or sum(min(a,cap) if cap else a for a in hist)>=100*len(hist):
                        keep.append(p)
                e[tag]=keep
            pending.append(e)

def stats(z,name):
    change=[e for e in z if e['ref']!=e[name]]
    old=score(change,'ref')['ref'];new=score(change,name)[name]
    days=sorted({e['day'] for e in z})
    diff=[]
    for day in days:
        m=score([e for e in z if e['day']==day],'ref '+name)
        diff.append(m[name][5]-m['ref'][5])
    gains=sum(e['w'] in e[name] and e['w'] not in e['ref'] for e in change)
    lost=sum(e['w'] not in e[name] and e['w'] in e['ref'] for e in change)
    assert new[1]-old[1]==gains-lost
    return dict(changed=len(change),gained=gains,lost=lost,delta=new[5]-old[5],
                days_up=sum(x>0 for x in diff),days_down=sum(x<0 for x in diff),
                best_day=max(diff),without_best=sum(diff)-max(diff))

def main():
    assert w.checks()
    rows=w.get_rows()
    w.choose_challengers=enrich
    try:out=w.replay(rows)
    finally:w.choose_challengers=OLD
    def freeze(name):
        a={}
        for t in [8,5]:
            for k,e in out[t].items():
                if k not in a and e.get(name):a[k]=dict(e,minute=t)
        return sorted(a.values(),key=lambda e:(e['day'],e['decision'],e['k']))
    z=freeze('ref');exact=freeze('pairs')
    assert score(z,'ref')['ref']==[2472,258,10.44,407100,489810,82710,120.32,104.25,19]
    assert len(exact)==2479
    venue_plan(z)
    variants=[m for m in FIRST if m!='warmModel']+CAPS
    methods=' '.join(['ref','slot1','slot2','slot3']+variants)
    for tag,subset in [('all',z),('pre',[e for e in z if e['day']<LATE]),('recent',[e for e in z if e['day']>=LATE]),
                       ('prev',[e for e in z if e['day']=='2026-12-27']),('dual',[e for e in z if e['dual']]),
                       ('hist',[e for e in z if e.get('history')]),('warm',[e for e in z if not e.get('history')])]:
        emit('score_'+tag,score(subset,methods))
        emit('delta_'+tag,{m:stats(subset,m) for m in variants})
        emit('first_'+tag,{m:summary([settle(e,e[m][:1]) for e in subset]) for m in ['ref']+variants[:7]})
    for tag,subset in [('all',exact),('recent',[e for e in exact if e['day']>=LATE]),('dual',[e for e in exact if e['dual']])]:
        emit('exact_'+tag,score(subset,' '.join(EX)))
    for by in ['v','day','bucket','band','source','vote','hasPrice']:
        for key in sorted(set(str(e.get(by)) for e in z)):
            group=[e for e in z if str(e.get(by))==key]
            emit('by_'+by+'_'+key,score(group,methods))
    days=sorted({e['day'] for e in z})
    ix=np.random.default_rng(281226).integers(len(days),size=(20000,len(days)))
    def totals(m):
        return np.array([score([e for e in z if e['day']==d],m)[m][3:5] for d in days])[ix].sum(axis=1).T
    s0,g0=totals('ref')
    for m in ['ref']+variants:
        s,g=totals(m)
        lowhigh=lambda a:np.percentile(a,[2.5,97.5]).round(2).tolist()
        emit('risk_'+m,[lowhigh(100*g/s),lowhigh(g-s-g0+s0)])
    emit('complete',True)

if __name__=='__main__':main()
