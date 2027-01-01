"""Tests of secondary pools. No labels, actual courses, closing odds or payouts accepted."""
from math import exp,log
from collections import Counter
from x20_turn_model import M,S,Z,O,norm,clip
from x20_prior_scenario import scenario
from x20_order_rules import marginal

def group(t):
    return ''.join(sorted(t))
def distill(book):
    return norm({t:1/p for t,p in sorted(book.items())})
def factors(q,grids):
    ref=q['dist']
    price=q['x']['book']
    book=distill(price) if price else ref
    moves={}
    for kind,key in (('pair',lambda t:t[:2]),('duo',lambda t:group(t[:2])),('trio',group)):
        delta=Counter()
        if kind in grids:
            implied=Counter()
            for t,p in sorted(book.items()):implied[key(t)]+=p
            for u,g in distill(grids[kind]).items():delta[u]=clip(log(g/implied[u]),.85)
        moves[kind]={t:delta[key(t)] for t in ref}
    return book,moves

def challengers(q,book,g):
    f=q['f']
    line=f['line']
    rows=f['rows']
    ref=q['dist']
    heads=marginal(book,1)
    p=norm({t:v*exp(.35*g['pair'][t]+.15*g['duo'][t]+.20*g['trio'][t]) for t,v in book.items()})
    new=marginal(p,1)
    out={}
    for mode in ('base','cross','runner','both'):
        scores=[]
        for i,a in enumerate(line[1:],1):
            z=rows[a]
            h=z['win']
            cond=z['moves']['player']
            if mode in ('both','cross'):h*=new[a]/heads[a]
            if mode in ('both','runner'):
                # A firmer inside runner favours a pass, an outside runner a sweep.
                def tilt(dist,head):
                    return sum(v*(1 if t[1] in line[i+1:] else -1 if t[1]==line[0] else 0)
                                for t,v in dist.items() if t[0]==a)/head
                shift=clip(tilt(p,new[a])-tilt(book,heads[a]),.25)
                cond=norm({m:v*exp(shift*{M:1,S:-1,Z:-.2,O:0}[m]) for m,v in cond.items()})
            scores.extend((a,m,h*cond[m]) for m in (M,S,Z))
        out[mode]=min(scores,key=lambda t:(-t[2],(M,S,Z).index(t[1]),line.index(t[0])))[:2]
    assert list(out['base'])==q['a']['paths'][0][:2]
    return out

def trial(base,q,grids):
    book,g=factors(q,grids)
    a=q['a']
    main=scenario(q['f'],a)['boat']
    ref=q['dist']
    outside=set(ref)-set(base)
    assert len(base)==8 and len(outside)==112
    def alter(score,n,restrict,force=False):
        # Select at most one replacement. The attractive price alone never triggers a swap.
        def pool(t):
            if restrict=='third':return t[:2]
            if restrict=='second':return t[0]
            return '*'
        best={}
        for t in sorted(outside):
            if restrict=='main' and t[0]!=main:continue
            if restrict=='attack' and t[:2]!=a['boat']+a['follow']:continue
            if restrict=='front' and t[0] not in (main,a['boat']):continue
            j=pool(t)
            if j not in best or score[t]>score[best[j]]:best[j]=t
        options=[(score[best[pool(t)]]-score[t],j,best[pool(t)]) for j,t in enumerate(base) if j>=8-n and pool(t) in best]
        if not options:return base
        gain,i,u=max(options)
        if gain<=1e-10 and not force:return base
        return base[:i]+[u]+base[i+1:]
    use={t:.35*g['pair'][t]+.15*g['duo'][t]+.20*g['trio'][t] for t in ref}
    combined={t:ref[t]*exp(use[t]) for t in ref}
    plans={'base':base,'control':alter(ref,3,'any')}
    for mode in ('third','second','any','main','attack','front'):
        plans[mode]=alter(combined,3,mode) if grids else base
    for kind in ('pair','trio','duo'):
        score={t:ref[t]*exp(.35*g[kind][t]) for t in ref}
        plans[kind]=alter(score,3,'any') if kind in grids else base
    # Study modest preference for tickets priced above their estimated chance.
    value={t:combined[t]*(ref[t]/book[t])**.20 for t in ref}
    plans['relative']=alter(value,3,'front') if grids else base
    plans['inside3']=alter(combined,8,'third') if grids else base
    plans['close']=alter(combined,3,'any') if grids and any(t[0]==a['boat'] for t in base) else base
    assert all(len(set(t))==len(t)==8 and len(set(t)-set(base))<=1 for t in plans.values())
    return plans,challengers(q,book,g)
