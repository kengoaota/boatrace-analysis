"""High payout coverage within 24 orders. Fixed rules, no fitted outcome thresholds."""
from collections import Counter, defaultdict
from math import sqrt
from random import Random
from x20_boxjoin import src, features, read
from x20_replay_cash import settle, summary

def propose(select,p,b,old,x,z,g,alert):
    out,_,new,prior=select(p,b,old,x,z,g)
    common=out['common']
    pool=sorted(z)
    other=[t for t in pool if t not in common]
    odds={t:float(z[t][1] or 0) for t in pool}
    prob={t:z[t][0] for t in pool}
    def signal(t):
        a,h,c=t
        position=(1+.22*(c in new)+.12*(c in prior))
        support=1+.18*(t[:2]==p[::-1])+.16*(t[:2]==alert)+.10*sum(t[:2] in x.get(k,[]) for k in ('X20','pairs'))
        return prob[t]*sqrt(min(150,odds[t]) or 1)*z[t][2]*z[t][3]*position*support
    def rank(items,key):
        return sorted(items,key=lambda t:(-key(t),t))
    def head(items):
        return rank(items,lambda t:sqrt(prob[t]/(odds[t] or 1))) if all(odds.values()) else rank(items,prob.get)
    def unique(*args):
        return list(dict.fromkeys(t for part in args for t in part))
    core=head(common)
    safe=head(pool)
    base=unique(common,safe)[:max(3,len(common))]
    picks=dict(full=pool,common=common,eight=b,third=out['new24'],core=base,
               chance8=safe[:8],model8=rank(pool,prob.get)[:8],
               market8=(sorted(pool,key=odds.get) if all(odds.values()) else safe)[:8])
    value=rank(other,signal)
    high=[t for t in value if odds[t]>=50]
    mid=[t for t in high if odds[t]<100]
    big=[t for t in high if odds[t]>=100]
    third=[t for t in high if t[2] in new]
    # Avoid adding a duplicate when a minimum of three orders required padding.
    def add(ts,n):
        return unique(base,ts)[:len(base)+n]
    def swap(ts,n):
        extra=[t for t in ts if t not in base][:n]
        return unique(extra,head(base))[:len(base)]
    split=unique(mid[:1],big[:1],high)
    picks['add_split']=add(split,2)
    picks['swap_third']=swap(third,1)
    # Separate the outsider-win order from the more common reversal of the two anchors.
    # All ranking uses pre-close fields. With no odds, only structural rules can nominate.
    outside=[t for t in other if t[0] not in p]
    def strength(t):
        a,h,c=t
        return sqrt(prob[t]/(odds[t] or 1))*z[t][2]*z[t][3]*(1+.45*(c in new)+.18*(c in prior)+.2*(a==alert[0])) if alert else prob[t]
    win=rank(outside,strength)
    long=[t for t in win if odds[t]>=50]
    newwin=[t for t in win if t[2] in new]
    attack=[t for t in win if t[0]==alert[:1]] if alert else []
    chase=[t for t in win if t[0] in ''.join(b[:3])[1:] and t[2] in prior]
    rev=rank([t for t in other if t[:2]==p[::-1]],strength)
    # Preserve the original order, including its existing high payouts.
    # Cap 1-2 extra tickets by trimming from the end of that order.
    def budget(xs,cap=6,n=1,keep=common):
        extras=[t for t in xs if t not in base][:n]
        target=min(len(base),cap)
        return unique(keep[:target-len(extras)],extras,keep,safe)[:target]
    def loss_guard(xs):
        # Only exchange one ticket priced at/below cost. Preserve all other orders.
        low=[t for t in base if 0<odds[t]<=len(base)]
        more=[t for t in xs if t not in base]
        if not low or not more:return base
        return [t for t in base if t!=low[-1]]+[more[0]]
    def protect(xs,cap):
        # Keep the first tickets until the cap. Use a spare slot or replace one short price.
        kept=base[:cap]
        drop=[t for t in kept if 0<odds[t]<=len(kept)]
        if xs and drop:kept=[t for t in kept if t!=drop[-1]]
        return unique(kept,xs[:1],base)[:cap]
    def pair_slots(r1,r2):return unique(r1[:1],r2[:1])
    guided=unique(newwin,long,win)
    two=pair_slots(guided,rev)
    candidates={'outside':win,'guided':guided,'long':long,'two':two,'thirdwin':newwin,
                'attack':attack,'chase':chase,'reverse':rev,'banded':split}
    picks={k:picks[k] for k in ('full','common','eight','third','core','add_split','swap_third')}
    for key,r in candidates.items():
        picks[key+'_cap']=budget(r,6,2 if key=='two' else 1)
        picks[key+'_same']=budget(r,8,2 if key=='two' else 1)
        picks[key+'_guard']=loss_guard(r)
        picks[key+'_spare']=protect(r,6)
    # In races where the two predictions disagree, give a slot to a reversal.
    # Otherwise retain the common core. Always play at least three tickets.
    for cap in (5,6,8):
        picks['guided'+str(cap)]=budget(guided,cap,1,core)
        picks['dual'+str(cap)]=budget(two if old and old!=p[1] else guided,cap,2 if old and old!=p[1] else 1)
        picks['spare'+str(cap)]=unique(base[:cap],guided[:1],rev[:1])[:cap]
    picks['isolated']=budget(newwin if new else chase,6)
    picks['outside_plus']=add(win,1)
    picks['guided_plus']=add(guided,1)
    picks['third_plus']=add(newwin,1)
    picks['two_plus']=add(two,2)
    picks['ordered']=budget(unique(newwin,attack,chase),6)
    picks['on_signal']=budget(unique(newwin,attack,chase),8)
    picks['signal_plus']=add(unique(newwin,attack,chase),1)
    picks['prioritize']=budget(guided,6,1,rank(common,signal))
    picks['balance5']=budget(guided,5)
    picks['standby']=budget(pair_slots(newwin,rev) if newwin else rev,6)
    picks['cap6']=base[:6]
    picks['cap5']=base[:5]
    for m,v in picks.items():
        assert len(set(v))==len(v)
        if m not in ('full','eight','common','third'):
            assert 3<=len(v)<=12 and set(v)<=set(pool),(m,p,v)
    return picks,odds

def metrics(rs):
    n,h,hit,cost,paid,net,roi,trim,days,refund=summary(rs)
    freq=lambda level:sum(r[4]>=level for r in rs)
    pp=lambda k:round(k*100/cost,2)
    return [n,round(cost/(100*n),2),h,hit,roi,net,round(100*sum(r[3]>r[2] for r in rs)/n,2),
            freq(3000),freq(5000),freq(10000),pp(paid-max(r[4] for r in rs)),trim,cost,paid,refund,
            len(set(r[0] for r in rs if r[4]>=5000))]

def compare(aa,bb):
    vals=defaultdict(lambda:[0]*6)
    for a,b in zip(aa,bb):
        assert a[:2]==b[:2]
        for i,v in enumerate([a[2],a[3],b[2],b[3],int(a[4]>=5000)-int(b[4]>=5000),int(a[4]>=10000)-int(b[4]>=10000)]):
            vals[a[0]][i]+=v
    daily=list(vals.values())
    rng=Random(270102)
    samples=[]
    for _ in range(2000):
        a,b,c,d,e,f=map(sum,zip(*rng.choices(daily,k=len(daily))))
        samples.append((round(100*(b/a-d/c),2),e,f))
    return [(sorted(s)[49],sorted(s)[1949]) for s in zip(*samples)]

def run(select):
    raw=read()
    lock=features()
    assert src.digest(raw)=='689ed2904bc4ca8d1f793f6730b832a7aa000faccb9b918d841cb58da5452111'
    assert src.digest(lock)=='898baee01c36f0c98a7281870b1f7bdd60c861c7c4a0d50770316e99c31ed759'
    data={(e['d'],e['k']):e for e in raw}
    tickets=[]
    stats=Counter()
    for d,k,z,g,source,move,card in lock:
        e=data[d,k]
        picks,odds=propose(select,e['pair'],e['b'],e['old'],e['x'],z,g,e['alert'])
        stats['complete_odds' if all(odds.values()) else 'no_odds']+=1
        tickets.append((d,k,picks,odds))
    assert len(tickets)==len(set((d,k) for d,k,_,_ in tickets))==len(data)==4001
    print('SEALED',src.digest(tickets),stats,flush=True)
    return evaluate(data,tickets)

def evaluate(data,tickets):
    groups=defaultdict(lambda:defaultdict(list))
    missing=Counter()
    for d,k,picks,odds in tickets:
        e=data[d,k]
        y=dict(e['y'],day=d,v=k[:2])
        w=y['w']
        tags=['all','live' if e['live'] else 'replay',
              'early' if d<'2026-12-25' else 'late' if d<'2027' else 'jan','V'+k[:2]]
        if y['pay']>=5000:
            level='big' if y['pay']>=10000 else 'mid'
            where='outside' if w not in picks['full'] else 'common' if w in picks['common'] else 'miss'
            missing[level,where]+=1
            if where=='miss':
                p=e['pair']
                o=odds[w]
                typ='forward' if w[:2]==p else 'reverse' if w[:2]==p[::-1] else 'first' if w[0]==p[0] else 'second' if w[0]==p[1] else 'other'
                missing[level,typ]+=1
                missing[level,'odds', 'none' if not o else 'below30' if o<30 else '30-50' if o<50 else '50-100' if o<100 else '100+']+=1
        for m,v in picks.items():
            result=settle(y,v)
            for tag in tags:groups[tag][m].append(result)
    print('MISSED',sorted(missing.items()))
    allrows=groups['all']
    assert summary(allrows['common'])[:7]==[4001,1560,38.99,2392900,1918970,-473930,80.19]
    assert len(groups['live']['common'])==129
    print('COLUMNS n avg hits hit roi net profitPct ge3 ge5 ge10 minus1 minus3 cost paid refunds highDays gain5 lose5 gain10 lose10')
    for tag,methods in sorted(groups.items()):
        if tag.startswith('V'):continue
        for m,rs in methods.items():
            diffs=[]
            for threshold in (5000,10000):
                diffs.extend([sum(a[4]>=threshold and not b[4] for a,b in zip(rs,methods['common'])),
                              sum(b[4]>=threshold and not a[4] for a,b in zip(rs,methods['common']))])
            print('RESULT',tag,m,*metrics(rs),*diffs)
    for m,rs in allrows.items():
        if m not in ('common','eight','full','third'):
            for name in ('early','late','jan','live','replay'):
                a=groups[name][m]
                assert len(a)==len(groups[name]['common'])
        if m in ('full','common','third'):continue
        vs=[(summary(v[m])[6],summary(v['common'])[6],sum(x[4]>=5000 for x in v[m]),sum(x[4]>=5000 for x in v['common'])) for t,v in groups.items() if t.startswith('V')]
        print('CHECK',m,len(vs),sum(a>b for a,b,c,d in vs),sum(c>d for a,b,c,d in vs),compare(rs,allrows['common']))
    print('DONE',len(tickets),len(allrows))
    return groups
