"""Frozen 9-29 Dec replay only. No forecast storage; no outcome enters proposals."""
from collections import Counter,defaultdict
from itertools import groupby
from pathlib import Path
import json
from x20_pair_budget import prepare,fit,distribution,arrange,LOCK
from x20_trio_history import records,describe,settle,digest,READ,BEFORE,CURRENT
from x20_trio_check import inputs,TICKET,PAYOUT
from x20_trio_gate import choose
from x20_spread_guard import exchange,score
from x20_stability_watch import compare,robust

def emit(k,v): print('REP',k,json.dumps(v,separators=(',',':'),allow_nan=False),flush=True)

def propose(b,orig,q,alert):
    a,u,e=q
    prefixes=list(dict.fromkeys(e+[t[:2] for t in a]))
    ins=lambda b,keys: list(dict.fromkeys(keys+b))[:len(b)]
    first=lambda keys:next(([t] for t in keys if t not in b),[])
    pairs=dict(mass=b,cover=ins(b,prefixes),flip=ins(b,first([t[::-1] for t in prefixes])),
        raw=ins(b,first(orig)),short=b[:-1] or b)
    # Cover the first absent prefix by replacing the weakest selected pair.
    pairs['one']=ins(b,first(prefixes))
    pairs['oneShort']=ins(pairs['short'],first(prefixes))
    m={'spread':q}
    t=a[0];x=t[:2];s=''.join(sorted(t))
    for name,condition in [('agree',x in b),('differ',x not in b)]:
        for alt,key in [('set',s),('pair',x),('reverse',x[::-1]+t[2]),('third',t[0]+t[2]+t[1])]:
            new=q
            if condition:
                if alt=='set' and key not in u:new=a[1:],u+[key],e
                if alt=='pair' and key not in e:new=a[1:],u,e+[key]
                if alt in ('reverse','third') and key not in a:new=[key]+a[1:],u,e
            m[name+alt]=new
    assert all(sum(map(len,p))==sum(map(len,q)) for p in m.values())
    return pairs,m

def replay():
    data=inputs();prep=prepare(data)
    archive=READ(Path('research/results/x20_stability_20261230.json'))
    meta=READ(Path('podium-fixed/meta.json'))
    assert meta['prediction']==TICKET and meta['settlement']==PAYOUT
    original={(e['day'],e['k']):e for e in records()}
    refunds=READ(Path('research/x20_refund_lanes_20261227.json'))
    allrows=[];mixed=[];pins={}
    for d,group in groupby(prep,key=lambda e:e['day']):
        if d not in LOCK:continue
        g=list(group);w,n=fit(prep,data,d,g[0]['X'].shape)
        checks=[];pred=[];traces=[]
        for p in g:
            prob=distribution(p['X'],w)
            f=arrange(prob,p['market'],p['x'])
            checks.append([p['key'],p['minute'],f]);b=f['mass80']
            e=original.get(p['key']);q=None
            if e:
                if e['alert']:
                    arm=choose(e['t'],e['price'])[0]
                    q=exchange(*e['t'][arm])
                else:q=(*e['t']['protect'],[])
                pred.append([e['k'],e['minute'],e['alert'],q])
            # A T5 mixed signal is never backfilled into a T8 pair (or vice versa).
            same=bool(e and e['minute']==p['minute'])
            pp,mm=propose(b,p['x'],q if same else (['123'],[],[]),same and e['alert'])
            if not same:
                pp={k:b if k not in ('short','oneShort') else pp['short'] for k in pp}
                mm={k:q for k in mm}
            traces.append([p['key'],p['minute'],pp,mm])
        assert digest(checks)==LOCK[d]
        assert digest(sorted(pred))==archive['daily'][d]['hash']['spread']
        pins[d]=[n,digest(traces)]
        for p,(_,_,pp,mm) in zip(g,traces):
            key=p['key'];e=original.get(key);r=data[key]
            refund=refunds.get('/'.join(key),'') if d<BEFORE else r.get('refund','')
            r=dict(r,refund=refund)
            b=pp['mass'];w=r['w'];s=settle(r,b)
            row=dict(day=d,v=r['v'],current=p['source']==CURRENT,book=p['book'],minute=p['minute'],
                alert=bool(e and e['alert']),points=len(b),cash={k:settle(r,t) for k,t in pp.items()},
                win=w[:2],price=r['pay2'],rank=b.index(w[:2])+1 if w[:2] in b else 0,refunded=bool(refund))
            allrows.append(row)
            if not e:continue
            assert (w,r['pay2'],refund)==(e['w'],e['pay2'],e['refund'])
            a,u,c=mm['spread']
            x=score(e,mm['spread']);assert x
            same=e['minute']==p['minute']
            other=settle(r,[t for t in b if t not in c])
            combined=x[:2]+tuple(x[i]+(other[i] if other else 0) for i in range(2,6))
            raw=x[:2]+tuple(x[i]+s[i] for i in range(2,6))
            assert combined[2]==raw[2]-len(set(c)&set(b))*100
            hit=x[4]>0
            reason='hit' if hit else 'wrongThird' if any(t[:2]==w[:2] for t in a) else 'order' if any(sorted(t)==sorted(w) for t in a) else 'reverse' if any(t[:2]==w[:2][::-1] for t in a) else 'rest'
            mixed.append(dict(day=d,v=r['v'],current=e['src']==CURRENT,strict=e['dual'],alert=e['alert'],
                reason=reason,band=e['flag'],high=e['pay']>=3000,aligned=same,thirdRelated=any(t[:2]==w[:2] for t in a),
                setRelated=any(sorted(t)==sorted(w) for t in a),overlap=bool(set(c)&set(b)),
                mHit=bool(s[4]),cash=dict({k:score(e,t) for k,t in mm.items()},both=raw,unique=combined,exact=s,ref=e['cash']['ref'])))
    assert len(mixed)==2868 and len(allrows)==2875
    assert describe([r['cash']['spread'] for r in mixed])[:7]==[2868,416,14.5,420300,618250,197950,147.1]
    assert describe([r['cash']['mass'] for r in allrows])[5:7]==[-517060,79.66]
    emit('sha',pins)
    return allrows,mixed

def detail(g,m):
    s=[e['cash'][m] for e in g]
    return dict(score=describe(s),positive=sum(r[3]>r[2] for r in s),hitLoss=sum(0<r[4] and r[3]<r[2] for r in s),
        hitEven=sum(0<r[4] and r[3]==r[2] for r in s),hitLossNet=sum(r[3]-r[2] for r in s if 0<r[4] and r[3]<r[2]),
        missNet=sum(r[3]-r[2] for r in s if not r[4]))
def report(g,base):
    return {m:[describe([r['cash'][m] for r in g]),compare([r['cash'][m] for r in g],[r['cash'][base] for r in g])] for m in g[0]['cash']} if g else {}
def main():
    p,z=replay()
    for base,rows in [('mass',p),('spread',z)]:
        for label,g in [('all',rows),('current',[e for e in rows if e['current']]),('alert',[e for e in rows if e['alert']]),
          ('latest',[e for e in rows if e['day']>=BEFORE]),('29',[e for e in rows if e['day']=='2026-12-29']),
          ('before',[e for e in rows if e['day']<'2026-12-24']),('strict',[e for e in rows if e.get('strict')]),
          ('other',[e for e in rows if not e['alert']])]:
            if not g:continue
            info=detail(g,base)
            if base=='spread':
                info.update(reasons=Counter(e['reason'] for e in g),wrongOrderMiss=sum(e['setRelated'] and e['reason']!='hit' for e in g),
                    high=Counter(e['reason'] for e in g if e['high']),overlap=sum(e['overlap'] for e in g),
                    both=detail(g,'unique'),aligned=sum(e['aligned'] for e in g))
            emit(base+'_'+label,dict(d=info,test=report(g,base)))
        for fld in ['day','v']:
            for k in sorted({e[fld] for e in rows}):
                emit(base+'_'+fld+'_'+k,report([e for e in rows if e[fld]==k],base))
        for m in rows[0]['cash']:
            if m!=base:
                b=[dict(day=e['day'],v=e['v'],new=e['cash'][m],old=e['cash'][base]) for e in rows]
                emit(base+'_ci_'+m,robust(b,'old',[]))
    for k,c in [('1-5',lambda e:e['points']<=5),('6-9',lambda e:6<=e['points']<=9),('10+',lambda e:e['points']>=10),
                ('two',lambda e:e['book']=='two'),('three',lambda e:e['book']=='three'),('none',lambda e:e['book']=='neither'),
                ('noRefundRace',lambda e:not e['refunded'])]:
        emit('points_'+k,detail([e for e in p if c(e)],'mass'))
    emit('complete',True)
if __name__=='__main__':main()
