"""Second, non-selective check: same alert count, same minimum odds, same days.
Matched counts are for retrospective diagnostics only. No new race predictions.
"""
from datetime import datetime,timedelta
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from x20_trio_check import inputs,records,READ,ready,read,digest,TICKET,PAYOUT,CURRENT
from x20_rank_study import official,emit,ROOT,NOW
from x20_rank_watch import market,summarize,forward,risk,pct,TRIPLES,ordered
import axis_trend_input_20261227 as feed

def data():
    src=inputs();past=records()
    assert digest(read('tickets'))==TICKET and digest(read('settlements'))==PAYOUT
    g=[]
    def add(d,k,m,cut,obs,w,pay,mode,source):
        book=obs['od3'];x=market(book)
        assert obs['decision']==cut-m*60
        assert (x is not None)==(mode!='missing_odds')
        if x:assert x['floor']==(mode=='alert')
        g.append(dict(day=d,k=k,v=k[:2],m=m,market=x,pay=pay,current=source==CURRENT,
                  rank=ordered(book,TRIPLES).index(w)+1 if x else None))
    for e in past:
        d,k,m=e['day'],e['k'],e['minute']
        r=src[d,k];o=r['windows'][str(m)]
        assert ready(r,m)=='ready' and (m==8 or (m==5 and ready(r,8)!='ready'))
        add(d,k,m,r['cut'],o,e['w'],e['pay'],e['flag'],e['src'])
    sched=READ(ROOT/NOW/'schedule.json')['races']
    races=READ(Path('locked')/NOW/'x20.json')['races']
    assert set(races)==set(sched)
    for k,r in races.items():
        z=r['methods']['xRough3'];m=z['m']
        cut=datetime.fromisoformat(NOW+'T'+sched[k]['deadline_jst']+':00+09:00')
        o=feed.features7(ROOT/NOW,k,cut,cut-timedelta(minutes=m))
        o['decision']=r['cut']-60*m
        assert z['live'] and m==8 and o['decision']<=z['at']<r['cut']-120 and cut.timestamp()==r['cut']
        e=official(READ(ROOT/NOW/'results'/(k+'.json')))
        assert e['w']==r['win'] and (e['pay']>=3000)==z['high']
        if o['od3']:assert [o['od3'][t] for t in z['p']]==z['odds']
        flag={'normal':'below_floor','alert':'alert','missing':'missing_odds'}[z['mode']]
        add(NOW,k,m,r['cut'],o,e['w'],e['pay'],flag,'saved')
    assert len(g)==len(set((x['day'],x['k']) for x in g))==3060
    return g

def check():
    # Test fixtures for hash separation, saved-minute use, pending and missing.
    day='2026-12-31'
    def test(pay):
        g=[];source={}
        for k,m,book,amount in [('a',8,{t:24 for t in TRIPLES},pay),('b',5,{},8400),
                               ('c',8,{t:13 for t in TRIPLES},4000),('d',8,{t:10 if t=='123' else 999 for t in TRIPLES},300)]:
            src=dict(cut=1000,windows={str(m):dict(od3=book,decision=1000-60*m)})
            e=dict(day=day,k=k,minute=m,decision=1000-60*m,pay=amount,w='123' if amount else None,source=CURRENT)
            source[day,k]=src;g.append((e,{},None))
        a={};forward(g,source,a.__setitem__)
        return a
    p=test(None);q=test(11000)
    assert p['popularityHash_'+day]==q['popularityHash_'+day] and p['popularitySettledHash_'+day]!=q['popularitySettledHash_'+day]
    y=p['popularity_'+day];assert y['pending']==1 and y['missingBookHigh']==1 and y['known'][:2]==[2,1] and y['floor'][:2]==[0,0]
    assert q['popularity_'+day]['union'][:2]==[2,2]
    assert market({'123':10}) is None
    assert market({t:13 for t in TRIPLES})['extra']
    emit('checks',True)

def group(g,k):
    out=defaultdict(list)
    for e in g:out[e[k]].append(e)
    return out

def comparison(g):
    # Only the existing non-alert subset. Use race key to break ties, never outcome.
    base=[e for e in g if not e['market']['floor']]
    for e in base:e['sameN']=False
    for d,rows in group(base,'day').items():
        n=sum(e['market']['extra'] for e in rows)
        for e in sorted(rows,key=lambda e:(-e['market']['low'],e['k']))[:n]:e['sameN']=True
    extra=[e for e in base if e['market']['extra']]
    alt=[e for e in base if e['sameN']]
    assert len(extra)==len(alt)
    def shared(e):return e['sameN'] and e['market']['extra']
    # Stratify on the identical decimal price of the single most popular ticket.
    bylow=defaultdict(list)
    for e in base:bylow[e['market']['low']].append(e)
    overlap=cases=success=controls=won=expected=0
    for low,rows in bylow.items():
        yes=[e for e in rows if e['market']['extra']]
        no=[e for e in rows if not e['market']['extra']]
        if not yes or not no:continue
        overlap+=1;cases+=len(yes);controls+=len(no)
        success+=risk(yes)[1];won+=risk(no)[1];expected+=len(yes)*risk(no)[1]/len(no)
    return dict(nonAlert=risk(base),added=risk(extra),fixed12=risk([e for e in base if e['market']['control']]),
        matchedN=risk(alt),both=risk([e for e in base if shared(e)]),
        onlyShare=risk([e for e in extra if not shared(e)]),onlyOdds=risk([e for e in alt if not shared(e)]),
        samePrice=dict(strata=overlap,extra=[cases,success,pct(success,cases)],
            control=[controls,won,pct(expected,cases)],lift=pct(success-expected,cases)))

def interval(g):
    rng=np.random.default_rng(20261230)
    def ci(a):
        a=a[np.isfinite(a)]
        return np.round(np.percentile(a,[2.5,97.5]),2).tolist() if len(a) else []
    def r(x):
        n,h=x.T
        return 100*h/np.where(n>0,n,np.nan)
    out={}
    for k in ('day','v'):
        by=group(g,k)
        labs=['2026-12-%02d'%i for i in range(9,30)] if k=='day' else sorted(by)
        n=len(labs)
        idx=rng.integers(n,size=(20000,n)) if k=='v' else ((rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3))%n).reshape(20000,-1)[:,:n]
        weights=np.column_stack([(idx==i).sum(1) for i in range(n)])
        def matrix(fn):
            return weights@np.array([risk([e for e in by[t] if fn(e)])[:2] for t in labs])
        a=matrix(lambda e:e['market']['extra'])
        b=matrix(lambda e:e.get('sameN'))
        low=matrix(lambda e:not e['market']['union'])
        alert=matrix(lambda e:e['market']['floor'])
        full=a+alert+low
        out[k]=dict(units=n,observed=sum(bool(by[t]) for t in labs),
            extraPrecision=ci(r(a)),vsRest=ci(r(a)-r(low)),vsSameN=ci(r(a)-r(b)),
            deltaPrecision=ci(r(alert+a)-r(alert)),deltaRecall=ci(100*a[:,1]/full[:,1]))
    return out

def main():
    check();rows=data()
    past=[e for e in rows if e['day']<NOW]
    today=[e for e in rows if e['day']==NOW]
    assert summarize(past)['extra'][:2]==[172,95] and summarize(today)['extra'][:2]==[18,13]
    for name,g in [('past',past),('early',[e for e in past if e['day']<'2026-12-28']),
                   ('last2',[e for e in past if e['day']>='2026-12-28']),('current',[e for e in past if e['current']]),('today',today)]:
        a=[e for e in g if e['market']]
        emit('summary_'+name,summarize(g))
        match=comparison(a)
        monitor=summarize(g)['matchedAfterClose']
        assert monitor['extra']==match['added'] and monitor['byMinimum']==match['matchedN']
        assert monitor['both']==match['both'][0]
        emit('match_'+name,match)
        if name=='past':
            emit('intervals',interval(a))
            emit('dateControl',{d:comparison([e for e in g if e['day']==d and e['market']]) for d in sorted(group(g,'day'))})
    emit('complete',True)
if __name__=='__main__':main()
