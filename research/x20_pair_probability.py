"""Pre-decision ordered pair features and ticket budgets. No settlement fields accepted."""
from itertools import permutations
from collections import Counter
import math
import numpy as np
from x20_shadow_direction import clean,P2,P3
from podium_models_20261227 import posterior
from datetime import datetime
from pathlib import Path
from itertools import groupby
from x20_trio_check import inputs
from x20_trio_history import READ,BEFORE,describe,emit,settle,digest,resample
from x20_replay_cash import check_cash

S=sorted(P2)
CURRENT='third_place_marginal_fallback'
def design(o):
    en=o.get('entry') or {};ex=o.get('ex') or {}
    t=o.get('t') or [];x=o.get('pairs') or [];fixed,rejected=o.get('ax') or ([],[])
    b=clean(o.get('od2'),P2);c=clean(o.get('od3'),P3)
    c2=Counter()
    for p in sorted(c):c2[p[:2]]+=1/c[p]
    m={p:1/b[p] for p in S} if b else c2
    mu=sum(m.values())
    mean=sum(ex[p][0] for p in ex)/6 if ex else 0.
    def boat(i):
        win,local,rank,engine,boat=en[i] if en else [5,35,'B1',35,50]
        speed,course=ex[i] if ex else [mean,int(i)]
        return [(win-5)*.6,(local-35)/25,{'A1':1,'A2':.5,'B1':0,'B2':-.5}.get(rank,0),
                (engine-35)/15,(boat-50)/15,min(2,max(-2,(mean-speed)*10)),
                (int(i)-int(course))/2,float(i in fixed),float(i in rejected),float(i in t)]
    features=[]
    for p in S:
        i,j=p
        ref=[int(i==str(k)) for k in range(1,6)]
        second=[int(j==str(k)) for k in range(1,6)]
        reverse=p[::-1]
        hist=[p in x,p in x[:2],reverse in x,reverse in x[:2]]
        quote=math.log(m[p]/mu) if m else 0.
        market3=math.log(c2[p]/sum(c2.values())) if c2 else 0.
        spread=market3-quote if c2 and b else 0.
        row=ref+second+boat(i)+boat(j)+[int(j)-int(i)==1,int(i)-int(j)==1,abs(int(i)-int(j))/4]+hist
        row+=[int(v and o['mode']==CURRENT) for v in hist]+[int(not m)*v for v in ref]+[spread,quote]
        features.append(row)
    z=np.asarray(features,dtype=float);z-=z.mean(axis=0)
    assert np.isfinite(z).all()
    return z,{p:m[p]/mu for p in S} if m else {},'two' if b else 'three' if c else 'neither'
def distribution(x,w):
    v=x@w
    q=np.exp(v-v.max());q=q/q.sum()
    return dict(zip(S,q.tolist()))

METHODS=['original','market10','fit8','fit10','fit12','mass80','mass85','floor10','rescue10','price10']

def arrange(prob,market,x):
    rank=sorted(S,key=lambda t:(-prob[t],t))
    m=sorted(S,key=lambda t:(-market[t],t)) if market else rank
    def mass(p):
        s=0
        for i,t in enumerate(rank):
            s+=prob[t]
            if s>=p:return rank[:i+1]
        return rank[:]
    p10=sum(prob[t] for t in rank[:10])
    best=rank[:10]
    rescue=list(dict.fromkeys(rank[:8]+x+rank))[:10]
    efficient=best
    if market:
        # At most one exchange. The calibrated probability may not fall below 80%.
        choices=rank[10:20]
        value=lambda t:prob[t]/market[t]
        options=[(value(t)-value(r),t,r) for t in choices for r in best
                 if p10-prob[r]+prob[t]>=.80 and value(t)>value(r)]
        if options:
            gain,t,r=max(options)
            best=[p for p in best if p!=r]+[t]
        efficient=sorted(rank[:15],key=lambda t:(-prob[t]/math.sqrt(market[t]),t))[:10]
    out=dict(original=x,market10=m[:10],fit8=rank[:8],fit10=rank[:10],fit12=rank[:12],
        mass80=mass(.8),mass85=mass(.85),floor10=best,rescue10=rescue,price10=efficient)
    assert all(len(t)==len(set(t)) and set(t)<=P2 for t in out.values())
    return out
def report(g):
    ans={}
    for m in METHODS:
        cols=describe([e['cash'][m] for e in g])
        ans[m]=[cols,round(sum(e['mass'][m] for e in g)*100/len(g),2) if g else None,
                 round(cols[3]/(100*len(g)),3) if g else None]
    win=[m for m,(s,_,_) in ans.items() if s[3] and s[1]*5>=4*s[0] and s[4]>=s[3]]
    return dict(methods=ans,passBoth=win)
def run():
    assert check_cash()
    rows=inputs()
    old=READ(Path('research/x20_refund_lanes_20261227.json'))
    prep=[];no=Counter()
    for key,r in sorted(rows.items()):
        assert not r['settled'] or r['settled']>r['cut']
        minute=next((m for m in (8,5) if r['windows'][str(m)].get('pairs')),None)
        if minute is None:
            if r['day']>='2026-12-09':no[r['day']]+=1
            continue
        o=r['windows'][str(minute)]
        assert o['decision']==r['cut']-60*minute
        X,m,book=design(o)
        prep.append(dict(day=key[0],key=key,minute=minute,X=X,market=m,book=book,
             source=o.get('mode'),x=o['pairs'],v=r['v'],decision=o['decision']))
    z=[];prev=[];hist={};manifest={}
    for d,group in groupby(prep,key=lambda e:e['day']):
        g=list(group)
        if d>='2026-12-09':
            midnight=datetime.fromisoformat(d+'T00:00:00+09:00').timestamp()
            earlier=[e for e in prev if rows[e['key']]['settled'] and rows[e['key']]['settled']<midnight]
            assert all(e['day']<d for e in earlier)
            hist[d]=len(earlier)
            train=np.stack([e['X'] for e in earlier]) if earlier else np.empty((0,*g[0]['X'].shape))
            target=np.array([S.index(rows[e['key']]['w'][:2]) for e in earlier],dtype=int)
            w=posterior(train,target,True)
            for p in g:
                prob=distribution(p['X'],w)
                p['tickets']=arrange(prob,p['market'],p['x'])
                p['mass']={m:sum(prob[t] for t in q) for m,q in p['tickets'].items()}
            manifest[d]=digest([[e['key'],e['minute'],e['tickets']] for e in g])
            z.extend(g)
        prev.extend(g)
    emit('lock',dict(trained=hist,hash=manifest,noPair=no,graded=len(z),
         minute=Counter(e['minute'] for e in z),source=Counter(e['source'] for e in z),
         book=Counter(e['book'] for e in z)))
    for e in z:
        r=rows[e['key']]
        refund=old.get('/'.join(e['key']),'') if e['day']<BEFORE else r.get('refund','')
        assert not set(refund).intersection(r['w'])
        result=dict(r,refund=refund)
        e['cash']={m:settle(result,t) for m,t in e['tickets'].items()}
    assert describe([e['cash']['original'] for e in z if e['day']=='2026-12-29'])[:10]==[216,52,24.07,108000,120250,12250,111.34,78.67,1,2500]
    current=[e for e in z if e['source']==CURRENT]
    for tag,g in [('all',z),('current',current),('early',[e for e in z if e['day']<BEFORE]),
       ('last2',[e for e in z if e['day']>=BEFORE]),('d29',[e for e in z if e['day']=='2026-12-29']),
       ('two',[e for e in z if e['book']=='two']),('three',[e for e in z if e['book']=='three']),
       ('missing',[e for e in z if e['book']=='neither'])]:
        emit('score_'+tag,report(g))
        if tag in ('all','current'):resample(g,METHODS,False,'market10','pair_'+tag)
    for field in ('day','v'):
        for k in sorted({e[field] for e in z}):
            g=[e for e in z if e[field]==k]
            emit(field+'_'+k,{m:describe([e['cash'][m] for e in g]) for m in ('original','market10','fit10','mass80','floor10')})
    emit('complete',True)

if __name__=='__main__':run()
