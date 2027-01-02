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
    def loss_guard(xs):
        # Only exchange one ticket priced at/below cost. Preserve all other orders.
        low=[t for t in base if 0<odds[t]<=len(base)]
        more=[t for t in xs if t not in base]
        if not low or not more:return base
        return [t for t in base if t!=low[-1]]+[more[0]]
    picks['long_guard']=loss_guard(long)
    picks['third_plus']=add(newwin,1)
    # Combined candidate. Replace a low price first. Otherwise add only when
    # the saved third pick supports an outsider and no quoted winner would
    # move from a profit to break-even or a loss at the new cost.
    def hybrid(allow,replace):
        n=len(base)
        drop=[t for t in base if 0<odds[t]<=n]
        extras=[t for t in long if t not in base]
        if drop and extras and replace:
            return [t for t in base if t!=drop[-1]]+[extras[0]]
        if not all(odds.values()) or any(n<odds[t]<=n+1 for t in base):return base
        addable=[t for t in newwin if t not in base and odds[t]>=50]
        return add(addable,1) if allow else base
    picks['hybrid']=hybrid(True,True)
    picks['support_only']=hybrid(True,False)
    picks['fixed_only']=hybrid(False,True)
    assert picks['fixed_only']==picks['long_guard']
    assert len(base)<=len(picks['hybrid'])<=len(base)+1
    picks={m:picks[m] for m in ('common','core','full','third','eight','add_split','third_plus','long_guard','support_only','hybrid')}
    # Strictly match common's per-race budget, including the 55 small tickets.
    # Preserve at least three core orders, no padding on the 1/2 order exceptions.
    def equal_budget(n,protected):
        size=len(common)
        if size<=3 or not all(odds.values()):return common
        targets=unique(mid[:1],big[:1])[:min(n,size-3)]
        if not targets:return common
        keep=list(common)
        for t in targets:
            choices=[a for a in keep if a in common and odds[a]<50]
            if protected:
                choices=[a for a in choices if odds[a]<=size]
            if not choices:break
            keep.remove(choices[-1])
            keep.append(t)
        return keep
    picks['equal_two']=equal_budget(2,False)
    picks['equal_guard']=equal_budget(2,True)
    for m in ('equal_two','equal_guard'):
        assert len(picks[m])==len(common)
    for m,v in picks.items():
        assert len(set(v))==len(v)
        if m not in ('full','eight','common','third','equal_two','equal_guard'):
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
    # Diagnostics only. Outcomes are not passed to propose().
    for label in ('all','live','replay','early','late','jan'):
        ref=groups[label]['common']
        for m in ('hybrid','long_guard','third_plus','support_only','common','core','add_split','equal_two','equal_guard'):
            rs=groups[label][m]
            days=defaultdict(int)
            for r,b in zip(rs,ref):days[r[0]]+=r[3]-r[2]-b[3]+b[2]
            high=[r for r in rs if r[4]>=5000]
            progressive=sum(r[4] for r in high)
            print('ROBUST',label,m,len(days),sum(v>0 for v in days.values()),sum(v<0 for v in days.values()),
                  sum(days.values())-max(days.values()),progressive,
                  sum(r[4] for r in rs if r[4]>=10000),
                  round(100*(sum(r[3] for r in rs)-progressive)/sum(r[2] for r in rs),2))
    for m in ('long_guard','third_plus','support_only','hybrid'):
        changed=Counter()
        for d,k,picks,odds in tickets:
            e=data[d,k]
            base=set(picks['core'])
            now=set(picks[m])
            assert len(now)<=9
            if now==base:continue
            key='swap' if base-now else 'add'
            changed[key]+=1
            w=e['y']['w']
            if w in now-base:changed['won_'+key]+=1
            if w in base-now:changed['lost_'+key]+=1
        print('ALTER',m,sorted(changed.items()))
    for t,v in sorted(groups.items()):
        if t.startswith('V'):
            print('SITE',t,*(i for m in ['common','long_guard','hybrid','equal_two','equal_guard'] for i in metrics(v[m])))
    for m in ('long_guard','hybrid','third_plus','equal_two','equal_guard','add_split'):
        for threshold in (5000,10000):
            print('EXTRA',m,threshold,[(d,k,data[d,k]['y']['w'],data[d,k]['y']['pay']) for d,k,picks,_ in tickets
                         if data[d,k]['y']['pay']>=threshold and data[d,k]['y']['w'] in set(picks[m])-set(picks['common'])])
    for m in ('common','equal_two','equal_guard','add_split','long_guard','hybrid','third_plus','third'):
        for level in (5000,10000):
            hist=Counter(r[0] for r in allrows[m] if r[4]>=level)
            increases=Counter(a[0] for a,b in zip(allrows[m],allrows['common']) if a[4]>=level and not b[4])
            print('DAYS',m,level,len(hist),len(increases),sum(increases.values()),max(increases.values(),default=0))
    print('DONE',len(tickets),len(allrows))
    return groups
