"""One-slot payout-band tests, Dec 09-29 archives plus a separate saved Dec 30.
All dates here have already been inspected. This is not an adoption test.
"""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timedelta
import numpy as np
from x20_trio_check import inputs,records,READ,ready,read,digest,TICKET,PAYOUT,CURRENT,describe
from x20_rank_study import official,emit,ROOT,NOW,pct
from x20_replay_cash import check_cash,settle
from x20_rank_features import TRIPLES,PAIRS,ordered
from x20_band_rules import frame,proposals,NAMES
import axis_trend_input_20261227 as feed

PRIOR=READ(Path('research/results/x20_popularity_20261230.json'))['study']
def lock(d,k,m,obs,base,status,mode):
    book=obs['od3'];exact=obs['od2'];x=obs.get('pairs') or [];t=obs.get('t') or []
    f=frame(book,exact,x,t)
    assert (f is None)==(status=='missing_odds'),(d,k)
    if f:
        assert f['signal']['floor']==(status=='alert')
        assert x and t and set(x)<=PAIRS and set(t)<=set('123456')
    q=proposals(base,f)
    assert all(len(p)==len(base) for p in q.values())
    return dict(day=d,k=k,v=k[:2],m=m,mode=mode,q=q,x=x,t=t,flag=status,
        exact=bool(f and f['has2']),extra=bool(f and f['signal']['extra']),
        share=f['share'] if f else None,frac=f['frac'] if f else None,
        side=f['side'] if f else None,ix=f['ix'] if f else {},place=f['place'] if f else {},
        book=book if f else {},b=ordered(exact,PAIRS))

def load_data():
    src=inputs()
    assert digest(read('tickets'))==TICKET and digest(read('settlements'))==PAYOUT
    locked={};truth={};arch=records()
    for e in arch:
        d,k,m=e['day'],e['k'],e['minute']
        r=src[d,k];o=r['windows'][str(m)]
        assert ready(r,m)=='ready' and (m==8 or (m==5 and ready(r,8)!='ready')) and o['decision']==e['decision']
        assert (e['w'],e['pay'],e['pay2'])==(r['w'],r['pay'],r['pay2'])
        q=e['t']['paired' if e['alert'] else 'protect'][0]
        locked[d,k]=lock(d,k,m,o,q,e['flag'],e['src'])
        truth[d,k]=e
    assert len(locked)==2868
    sched=READ(ROOT/NOW/'schedule.json')['races']
    races=READ(Path('locked')/NOW/'x20.json')['races']
    assert set(races)==set(sched) and len(races)==192
    for k,r in races.items():
        z=r['methods']['xRough3'];m=z['m']
        cut=datetime.fromisoformat(NOW+'T'+sched[k]['deadline_jst']+':00+09:00')
        at=cut-timedelta(minutes=m)
        assert cut.timestamp()==r['cut'] and m==8 and z['live'] and at.timestamp()<=z['at']<r['cut']-120
        obs=feed.features7(ROOT/NOW,k,cut,at)
        for name,field in [('X20','pairs'),('third','t')]:
            method=r['methods'].get(name)
            if method:
                assert method['live'] and method['m']==m and method['at']==z['at']
                obs[field]=method['p']
        if obs['od3']:assert [obs['od3'][t] for t in z['p']]==z['odds']
        status={'normal':'below_floor','alert':'alert','missing':'missing_odds'}[z['mode']]
        locked[NOW,k]=lock(NOW,k,m,obs,z['p'],status,'saved')
    # Confirm settlement only after the plans have been committed in memory.
    for k,r in races.items():
        e=official(READ(ROOT/NOW/'results'/(k+'.json')))
        assert e and e['w']==r['win'] and e['pay'] and e['pay2']
        truth[NOW,k]=dict(day=NOW,k=k,v=k[:2],**e)
        z=r['methods']['xRough3'];row=settle(truth[NOW,k],z['p'])
        assert z['result']==[int(row[4]>0),row[2],row[3]] and z['refund']==row[5]
    assert locked.keys()==truth.keys()
    return locked,truth

def grade(a,e):
    w=e['w'];pair=w[:2];x=a['x'];t=a['t'];base=a['q']['base']
    assert w in TRIPLES and e['pay']>0 and not (set(w)&set(e.get('refund') or ''))
    hit=w in base
    prefix=any(p[:2]==pair for p in base)
    family=any(set(w)==set(p) for p in base)
    cause='hit' if hit else 'both' if prefix and family else 'third' if prefix else 'order' if family else 'other'
    tier=0 if e['pay']<3000 else 1 if e['pay']<10000 else 2
    cash={k:settle(e,q) for k,q in a['q'].items()}
    assert all(s[2]==cash['base'][2] for s in cash.values())
    price=a['book'].get(w)
    prior=None if price is None else 0 if price<30 else 1 if price<100 else 2
    ex=a['b'];pairRank=a['ix'].get(pair)
    return dict(a,cash=cash,w=w,pay=e['pay'],tier=tier,prior=prior,cause=cause,
                xHit=pair in x,reverse=pair[::-1] in x,tHit=w[2] in t,rank=pairRank,
                top2=bool(ex and pair in ex[:5]),nThird=len(set(t)-set(pair)),
                placeWin=a['place'].get(w),
                exactCash=settle(e,x) if x and e['pay2'] else None,
                favCash=settle(e,ex[:5]) if ex and x and e['pay2'] else None)

def diagnosis(g):
    z=[e for e in g if e['x'] and e['t']]
    a=[e for e in z if e['xHit']]
    x=[e for e in z if e['b']]
    b=[e for e in g if e['rank']]
    return dict(n=len(g),causes=dict(Counter(e['cause'] for e in g)),
        odds15=[sum(e['prior']==j for e in g) for j in (0,1,2,None)],
        X20=[len(z),len(a),sum(e['tHit'] for e in a),sum(not e['xHit'] and e['reverse'] for e in z),
             sum(not e['xHit'] and e['reverse'] and e['tHit'] for e in z),
             sum(e['tHit'] for e in z),sum(e['xHit'] and e['tHit'] and e['cause']!='hit' for e in z)],
        blocked=[sum(e['nThird']==i for e in a) for i in (0,1,2)],
        exact=[len(x),sum(e['top2'] for e in x),sum(e['top2'] and e['tHit'] for e in x)],
        rank=[sum(l<=e['rank']<=h for e in b) for l,h in ((1,5),(6,10),(11,15),(16,30))],
        third=[sum(e['placeWin']==i for e in b) for i in range(1,5)])
def explain(g):return [diagnosis([e for e in g if e['tier']==i]) for i in range(3)]

def auc(g,score,positive):
    from itertools import groupby
    k=0;wins=0;s=0
    for _,a in groupby(sorted(g,key=score),score):
        rows=list(a);p=sum(int(positive(e)) for e in rows);n=len(rows)-p
        s+=p*(k+n/2);k+=n;wins+=p
    return round(s/(k*wins),4) if k and wins else None

def profile(g):
    b=[e for e in g if e['share']]
    a=[e for e in b if e['tier']]
    return dict(n=len(b),choose={key:[sum(e['side']==key and e['tier']==i for e in b) for i in range(3)]
        for key in ['third','outside']},
        auc=[auc(b,lambda e:e['share'][1],lambda e:e['tier']==1),
             auc(b,lambda e:e['share'][2],lambda e:e['tier']==2),
             auc(a,lambda e:e['frac'],lambda e:e['tier']==2)],
        high=[sum(e['tier']==i for e in a) for i in (1,2)])

def details(g,k):
    b=[e['cash'][k] for e in g]
    plus=[e for e in g if e['cash'][k][4]>0 and e['cash']['base'][4]==0]
    neg=[e for e in g if e['cash'][k][4]==0 and e['cash']['base'][4]>0]
    def tiers(a):return [sum(e['tier']==i for e in a) for i in range(3)]
    z=[e for e in g if e['q'][k]!=e['q']['base']]
    delta=sorted([e['cash'][k][3]-e['cash']['base'][3] for e in g],reverse=True)
    return dict(summary=describe(b),hits=tiers([e for e in g if e['cash'][k][4]>0]),changed=len(z),
        gain=tiers(plus),loss=tiers(neg),delta=sum(delta),
        noBestGain=sum(delta)-max([0]+delta),noTenGains=sum(delta)-sum(x for x in delta[:10] if x>0),
        changedCash=describe([e['cash'][k] for e in z])[:7])
def compare(g,keys=NAMES):return {name:details(g,name) for name in keys}
def quick(g):
    return {name:[*describe([e['cash'][name] for e in g])[:7],
        sum(e['cash'][name][4]>0 and e['tier']==1 for e in g),sum(e['cash'][name][4]>0 and e['tier']==2 for e in g),
        sum(e['q'][name]!=e['q']['base'] for e in g)] for name in NAMES}

def audit(g,label):
    now=label=='today'
    a=[e for e in g if e['flag']=='alert'];extra=[e for e in g if e['extra']]
    ok=[e for e in g if e['rank']]
    same=[e for e in g if e['favCash'] and e['exactCash']]
    if label in ('today','past'):
        assert len(ok)==(187 if now else 2258)
        assert details(a,'base')['summary']==PRIOR['alert_'+label]['tickets']['paired']
        assert len(extra)==(18 if now else 172)
    emit('all_'+label,compare(g))
    emit('alert_'+label,compare(a,NAMES[:-1]))
    emit('extra_'+label,compare(extra,('base','extra')))
    emit('causes_'+label,dict(all=explain(g),alert=explain(a),valid=explain(ok)))
    emit('predict_'+label,dict(all=profile(ok),alert=profile(a),extra=profile(extra)))
    exact=[e['exactCash'] for e in g if e['exactCash']]
    complete=[e for e in g if e['exactCash'] and e['exactCash'][2]==500]
    emit('two_'+label,dict(graded=describe(exact),five=describe([e['exactCash'] for e in complete]),
        same=describe([e['exactCash'] for e in same]),top=describe([e['favCash'] for e in same]),
        counts=dict(Counter(s[2]//100 for s in exact))))

def bootstrap(g,label):
    rng=np.random.default_rng(20261230)
    def ci(a):return np.percentile(a,[2.5,97.5]).round(2).tolist()
    for key in ['day','v']:
        labs=sorted({e[key] for e in g});n=len(labs)
        if key=='day':labs=['2026-12-%02d'%i for i in range(9,30)];n=len(labs)
        idx=rng.integers(n,size=(20000,n)) if key=='v' else ((rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3))%n).reshape(20000,-1)[:,:n]
        weights=np.column_stack([(idx==i).sum(1) for i in range(n)])
        blocks=[[e for e in g if e[key]==t] for t in labs]
        def matrix(k):
            return np.array([[sum(e['cash'][k][i] for e in block) for i in (2,3)] for block in blocks],dtype=np.int64)
        ref=matrix('base');out={}
        for k in NAMES:
            a=matrix(k)
            assert np.array_equal(a[:,0],ref[:,0])
            stake,paid=(weights@a).T
            net=a[:,1]-a[:,0];diff=a[:,1]-ref[:,1]
            out[k]=dict(roi=ci(100*paid[stake>0]/stake[stake>0]),diff=ci(weights@diff),
                omitBest=int(net.sum()-max(net.max(),0)),omitBestGain=int(diff.sum()-max(diff.max(),0)),
                pos=int((diff>0).sum()),neg=int((diff<0).sum()),units=n)
        emit('resample_'+label+'_'+key,out)

def run():
    assert check_cash()
    locked,truth=load_data()
    z=[grade(a,truth[k]) for k,a in sorted(locked.items())]
    old=[x for x in z if x['day']<NOW];today=[x for x in z if x['day']==NOW]
    assert details(today,'base')['summary'][:2]==[192,24]
    for name,g in [('past',old),('today',today),('current',[e for e in old if e['mode']==CURRENT]),
                   ('early',[e for e in old if e['day']<'2026-12-28']),('last2',[e for e in old if e['day']>='2026-12-28'])]:
        audit(g,name)
    bootstrap(old,'past');bootstrap([e for e in old if e['flag']=='alert'],'alert')
    emit('odds_present',quick([e for e in old if e['exact']]))
    emit('odds_missing',quick([e for e in old if not e['exact']]))
    for n in [1,2,3]:emit('points_'+str(n),quick([e for e in old if len(e['q']['base'])==n]))
    for d in sorted({e['day'] for e in z}):
        g=[e for e in z if e['day']==d]
        forecast=digest([[e['k'],e['m'],e['flag'],e['q'],e['share']] for e in g])
        settled=digest([[e['k'],e['w'],e['pay'],e['cash']] for e in g])
        assert len(g)==PRIOR['coverage'][d]['saved']
        emit('day_'+d,dict(choices=forecast,settlement=settled,counts=dict(Counter(e['flag'] for e in g)),cash=quick(g)))
    for v in sorted({e['v'] for e in old}):emit('venue_'+v,quick([e for e in old if e['v']==v]))
    emit('complete',True)
if __name__=='__main__':run()
