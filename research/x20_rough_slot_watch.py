"""Prospective controls for the existing alert. No influence on WATCH or review_signal."""
from collections import Counter
from hashlib import sha256
import json
from x20_rough_lone import portfolios
from x20_rough_mix import metrics,mix
from x20_rough_slots import cause
from x20_replay_cash import settle

START='2026-12-30'
CURRENT='third_place_marginal_fallback'
KEYS=('cap3','pairedThird','lone','loneThin')

def select(b,base,obs):
    if b['status']!='alert':return {}
    q=portfolios(base,b['picks'],obs['od3'],obs['pairs'],obs['t'])
    assert q['cap3']==mix(base,b['picks'],base)['cap3']
    return {k:q[k] for k in KEYS}

def digest(rows):
    lines=sorted([[e['day'],e['k'],e['minute'],status,e['protect'],q] for e,status,q in rows])
    return sha256(json.dumps(lines,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def evaluate(rows,detail=False):
    flagged=[(e,q) for e,_,q in rows if q]
    out=dict(availability=dict(Counter(s for _,s,_ in rows)),alerts=len(flagged),
        high=sum(e['pay']>=3000 for e,q in flagged),one=sum(len(e['protect'])==1 for e,q in flagged))
    for k in KEYS:
        charged=[settle(e,q[k]) for e,q in flagged]
        cash=metrics(charged)
        assert cash[3]==300*len(flagged)
        full=metrics([settle(e,q[k] if q else e['protect']) for e,_,q in rows])
        diff=Counter();gain={'day':Counter(),'v':Counter()}
        for (e,q),r in zip(flagged,charged):
            b=settle(e,q['cap3'])
            if set(q[k])!=set(q['cap3']):diff['changed']+=1
            if (r[4]>0)!=(b[4]>0):
                field='added' if r[4]>0 else 'lost'
                diff[field]+=1
                if e['pay']>=3000:diff[field+'High']+=1
            for axis in gain:gain[axis][e[axis]]+=r[3]-b[3]
        net=sum(gain['day'].values())
        out[k]=dict(alert=cash,whole=full,vsCap=[diff[z] for z in ('changed','added','lost','addedHigh','lostHigh')]+[net])
        if detail:
            out[k]['noBestGain']={a:net-max([0,*d.values()]) for a,d in gain.items()}
            out[k]['highCause']=dict(Counter(cause(e['w'],q[k]) for e,q in flagged if e['pay']>=3000))
    return out

def report(days,sources,emit):
    pool=[]
    for d,g in sorted(days.items()):
        if d<START:continue
        daily=[]
        for e,b in g:
            assert e['day']==d and e['minute'] in (8,5)
            r=sources[d,e['k']]
            obs=r['windows'][str(e['minute'])]
            assert obs['decision']==r['cut']-e['minute']*60
            q=select(b,e['protect'],obs)
            daily.append((e,b['status'],q))
        emit('roughSlotHash_'+d,digest(daily))
        emit('roughSlot_'+d,evaluate(daily))
        pool.extend(daily)
    emit('roughSlot_since_20261230',evaluate(pool,True))
    emit('roughSlot_current_since_20261230',evaluate([r for r in pool if r[0]['source']==CURRENT],True))
    from x20_podium_watch import report as podium_report
    podium_report(days,sources,select,emit)
