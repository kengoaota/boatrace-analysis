"""One pre-close ticket exchange. The frozen baseline and the stake are shared by all tests."""
from collections import Counter, defaultdict
from math import sqrt
from random import Random
import x20_single_anchor as base
from x20_replay_cash import settle
from x20_boxjoin_tail import metrics

base.data.PIN='cf179bc6cc4c45ebe492325baeb7e873210709c3'
ORIGINAL=base.options
NAMES='common risk crossover market model blend value price15 price20 relative within7 edge guarded p15 p150 p200 r10 r20 half twoThird blendHalf marketHalf crossFit dual'.split()
def protect(pair,b,dist,book,styles,attack):
    plans,reason=ORIGINAL(pair,b,dist,book,styles,attack)
    c=plans['common']
    out={m:plans.get(m,c)[:] for m in NAMES}
    new=next(iter(set(plans['risk'])-set(c)),None)
    if not new:return out,(reason,None)
    old,=set(c)-set(plans['risk'])
    pool=[t for t in c[5:] if book[t]<50]
    # Only pre-close inputs. No realized price, race result, venue or date is used as a gate.
    def put(m,t):
        out[m]=[u for u in c if u!=t]+[new]
    def least(key):
        return min(pool,key=lambda t:(key(t),-c.index(t)))
    prob=lambda t:dist[t]
    fair=lambda t:sqrt(dist[t]/book[t])
    value=lambda t:dist[t]*min(book[t],150)
    market=least(lambda t:1/book[t])
    model=least(prob)
    blend=least(fair)
    cheap=least(value)
    for name,removed in [('market',market),('model',model),('blend',blend),('value',cheap)]:
        put(name,removed)
    if book[market]>=15:put('price15',market)
    if book[market]>=20:put('price20',market)
    if fair(blend)<=2*fair(new):put('relative',blend)
    if len(c)>=7:put('within7',blend)
    if value(cheap)<value(new):put('edge',cheap)
    if value(blend)<value(new):put('guarded',blend)
    # These variants only change whether the preselected replacement is worth the risk.
    if book[old]>=15:put('p15',old)
    if book[new]<=150:put('p150',old)
    if book[new]<=200:put('p200',old)
    if prob(new)*10>=prob(old):put('r10',old)
    if prob(new)*5>=prob(old):put('r20',old)
    if value(new)*2>=value(old):put('half',old)
    if value(new)*3>=value(old)*2:put('twoThird',old)
    if value(new)*2>=value(blend):put('blendHalf',blend)
    if book[old]>=15 and value(new)*2>=value(old):put('marketHalf',old)
    if reason=='weak' or value(new)*2>=value(old):put('crossFit',old)
    if book[new]<=150 or prob(new)*5>=prob(old):put('dual',old)
    for m,v in out.items():
        assert c[:5]==v[:5] and len(c)==len(v)==len(set(v))
        assert set(v)-set(c)<={new}
        assert len(set(c)-set(v))<=1
    return out,(reason,[len(c),c.index(old)+1,book[old],book[new],round(dist[old],8),round(dist[new],8)])

def analyze():
    extra=[]
    def preclose(*args):
        bets,(reason,info)=protect(*args)
        extra.append(info)
        return bets,reason
    base.options=preclose
    frozen,answers=base.prepare()
    assert len(extra)==len(frozen)
    groups=defaultdict(lambda:defaultdict(list))
    changes=Counter()
    breakdown=defaultdict(Counter)
    dates=defaultdict(Counter)
    for (d,k,block,live,p,plans,why),info in zip(frozen,extra):
        y=answers[d,k]
        tags=['all','saved' if live else 'replay','train' if d<'2026-12-25' else 'late' if d<'2027' else 'jan','V'+k[:2]]
        if d==base.D2 and k=='24-12':tags.append('new')
        else:tags.append('prior')
        score={m:settle(y,plans[m]) for m in NAMES}
        if 'new' in tags:print('ONLY',p,y['w'],y['pay'],why,[m for m,r in score.items() if r[4]],info)
        if info and 'prior' in tags:
            n,i,price,high,_,_=info
            for tag in ('count'+str(n),'position'+str(i), 'under10' if price<10 else '10to20' if price<20 else '20to30' if price<30 else '30to50'):
                breakdown[tag].update(n=1,lost=int(bool(score['common'][4] and not score['risk'][4])),
                    added=int(bool(score['risk'][4] and not score['common'][4])),
                    big=int(score['risk'][4]>=10000 and not score['common'][4]),delta=score['risk'][3]-score['common'][3])
        for tag in tags:
            for m,r in score.items():
                groups[tag][m].append(r)
                changes[tag,m]+=plans[m]!=plans['common']
    assert metrics(groups['prior']['risk'])[:6]==[4070,5.99,1533,37.67,82.98,-414780]
    assert metrics(groups['prior']['common'])[:6]==[4070,5.99,1587,38.99,80.07,-485630]
    print('BREAK',dict(breakdown))
    print('FIELDS n avg hits hitPct roi net profitPct h3 h5 h10 minus1 minus3 cost paid refund days5 changed recover newLost missedGains extraBig lostCommonBig addedBigDays bestDayRemoved betterDays worseDays')
    for tag,g in sorted(groups.items()):
        a,b=g['common'],g['risk']
        for m,rs in g.items():
            assert all(x[:3]==y[:3] for x,y in zip(a,rs))
            if tag.startswith('V'):
                print('VENUE',tag,m,*metrics(rs))
                continue
            regained=newlost=missed=extra=lostbig=0
            di=Counter()
            bigdays=set()
            for x,y,z in zip(a,b,rs):
                regained+=bool(x[4] and not y[4] and z[4])
                newlost+=bool(x[4] and y[4] and not z[4])
                missed+=bool(not x[4] and y[4] and not z[4])
                if z[4]>=10000 and not x[4]:
                    extra+=1
                    bigdays.add(z[0])
                lostbig+=bool(x[4]>=10000 and not z[4])
                di[z[0]]+=z[3]-x[3]
            print('RESULT',tag,m,*metrics(rs),changes[tag,m],regained,newlost,missed,extra,lostbig,len(bigdays),
                  sum(di.values())-max(di.values()),sum(v>0 for v in di.values()),sum(v<0 for v in di.values()))
            if tag=='prior' and m=='common':assert regained==80
    g=groups['all']
    # Paired calendar-day bootstrap; exploratory only.
    for m,rs in g.items():
        if m=='common':continue
        days=defaultdict(lambda:[0,0,0])
        for a,b,r in zip(g['common'],g['risk'],rs):
            val=days[r[0]]
            val[0]+=r[2];val[1]+=r[3]-a[3];val[2]+=r[3]-b[3]
        rng=Random(20270103)
        draws=[]
        for i in range(2000):
            s,c,d=map(sum,zip(*rng.choices(list(days.values()),k=len(days))))
            draws.append((round(100*c/s,2),round(100*d/s,2)))
        print('CI',m,[(sorted(col)[49],sorted(col)[1949]) for col in zip(*draws)])
    # Select a conservative candidate on Dec 9-24 only. Require comparable hit counts
    # and retaining at least four of five incremental big payouts, then minimize lost hits.
    training=groups['train']
    def big(m):
        return sum(r[4]>=10000 and not b[4] for r,b in zip(training[m],training['common']))
    def fit(m):
        rows=training[m]
        return (sum(bool(x[4]) for x in rows),sum(x[3] for x in rows))
    candidates=[m for m in NAMES if m!='common' and 5*big(m)>=4*big('risk') and fit(m)[1]>=fit('risk')[1]]
    selected=max(candidates,key=fit)
    print('SPLIT',selected,candidates)
    for m in NAMES:
        later=[r for r in g[m] if r[0]>='2026-12-25']
        print('AFTER',m,*metrics(later))
        kept=[a for a,b in zip(g['risk'],g[m]) if a[4]>0 and not b[4]]
        print('GIVENUP',m,len(kept),sum(a[4] for a in kept))
    for m in NAMES:
        if m=='common':continue
        vs=[(sum(r[3] for r in rows[m])-sum(r[3] for r in rows['risk']),sum(bool(r[4]) for r in rows[m])-sum(bool(r[4]) for r in rows['risk'])) for tag,rows in groups.items() if tag.startswith('V')]
        print('PAIRED',m,sum(p>0 for p,h in vs),sum(p<0 for p,h in vs),sum(h>0 for p,h in vs),sum(h<0 for p,h in vs))
    for m in dict.fromkeys(['common','risk',selected]):
        test=[r for r in g[m] if r[0]>='2026-12-25']
        print('LATER',m,*metrics(test))
    print('PASS',len(frozen),len(set(k[:2] for d,k,*_ in frozen)))
if __name__=='__main__':analyze()
