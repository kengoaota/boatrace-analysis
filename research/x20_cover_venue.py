"""Dawn-only per-venue corrections to the course distribution; paired scoring and settlement."""
from collections import Counter,defaultdict
from math import exp
from x20_cover_head import heads
from x20_prior_test import slate,racers
from x20_cross_trial import bytime
from x20_wall8_engine import dawn
from x20_replay_cash import summary,settle
from x20_turn_model import norm,clip,M,S,Z
from x20_scene_source import digest

def methods(v,base,q,stats):
    f=q['f']
    a=q['a']
    line=f['line']
    raw=heads(f,'blend')
    prior={b:(r['win']+r['tuned'])/2 for b,r in f['rows'].items()}
    # Shrink the gap between expected and observed course wins, not raw win rates.
    bias={b:clip(stats[v][str(j)]/(stats[v]['n']+100)*4,.30) for j,b in enumerate(line)}
    plans={}
    for mode,p in [('plain',prior),('venue',norm({b:prior[b]*exp(bias[b]) for b in line}))]:
        loc=sorted(line,key=lambda b:-p[b])
        if mode=='plain':assert ''.join(loc)==raw['order']
        ranked=sorted(((b,m,p[b]*f['rows'][b]['moves']['player'][m]) for m in (M,S,Z) for b in line[1:]),key=lambda u:-u[2])
        lead=loc[0]
        adv=next(b for b in loc if b!=line[0])
        pair=next(x for x in ranked if x[0]==adv)
        # Require corroboration before choosing another challenger.
        picks={'joint':ranked[0][:2],
               'strong':pair[:2] if pair[2]>=.90*a['prob'] else (a['boat'],a['move'])}
        plans[mode]=[loc[0],adv,picks]
    # Inspect timing-neutral replacement portfolios; all standings and prices are pre-race.
    ref=q['dist']
    w=raw['order'][0]
    def rebalance(weight,gate):
        odds=q['x']['book']
        if not odds:return base
        ranks={t:ref[t]*exp(bias[t[0]])*(ref[t]*odds[t])**weight for t in ref}
        drops=[t for t in base[5:] if sum(t[0]==u[0] for u in base)>1]
        if not drops:return base
        pool=[t for t in sorted(ref) if t not in base and t[0] in raw['order'][:2] and (not gate or t[0] not in {u[0] for u in base})]
        if not pool:return base
        add=max(pool,key=ranks.get)
        remove=min(drops,key=ranks.get)
        return [add if t==remove else t for t in base] if ranks[add]>ranks[remove] else base
    return plans,prior,{'base':base,'local':rebalance(0,False),'relative':rebalance(.35,False),'diverse':rebalance(.35,True)}

def audit():
    batches=defaultdict(list)
    for row in slate():batches[row[0]].append(row)
    stats=defaultdict(Counter)
    pending=[]
    scores=defaultdict(Counter)
    bags=defaultdict(list)
    for d,rows in sorted(batches.items()):
        later=[]
        for stamp,v,counts in pending:
            if stamp<dawn(d):stats[v].update(counts)
            else:later.append((stamp,v,counts))
        pending=later
        for _,k,base,q,info,y in rows:
            plans,prior,tickets=methods(k[:2],base,q,stats)
            if not y.get('w'):continue
            for tag in bytime(d):
                for name,t in tickets.items():
                    assert len(set(t))==len(t)==8
                    bags[tag,name].append(settle(dict(y,day=d,v=k[:2]),t))
            if not racers(y) or not y.get('style'):continue
            w=y['w'][0]
            j={str(i):int(w==b)-prior[b] for i,b in enumerate(q['line'])}
            if y.get('known'):pending.append((y['known'],k[:2],dict(j,n=1)))
            for name,(first,out,picks) in plans.items():
                for tag in bytime(d):
                    scores[tag,name].update(n=1,first=w==first,outside=w==out,
                        **{key:int(pair==(w,y['style'])) for key,pair in picks.items()})
    for k,z in scores.items():print('LOCAL',*k,dict(z))
    for k,b in bags.items():
        z=summary(b)
        print('EQUAL',*k,z[1],z[6],z[7],z[5])
if __name__=='__main__':audit()
