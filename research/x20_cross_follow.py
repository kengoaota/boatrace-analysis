"""No actual first-place starter is used to set the expected order. Split hit counts from cash."""
from collections import Counter,defaultdict
from x20_cross_input import load,racers
from x20_cross_rules import factors
from x20_cross_trial import workflow,bytime
from x20_prior_scenario import scenario
from x20_order_rules import marginal
from x20_turn_model import M,Z,S,E
from x20_scene_source import digest
from math import exp

def follow(dist,head):
    pool={t:p for t,p in sorted(dist.items()) if t[0]==head}
    orders=marginal(pool,2)
    pair=max(orders,key=orders.get)
    return max((t for t in pool if t[:2]==pair),key=pool.get)

def propose(base,q,grids):
    a=q['a']
    main=scenario(q['f'],a)
    b=main['boat']
    ref=q['dist']
    book,v=factors(q,grids)
    blend={t:p*exp(.35*v['pair'][t]+.20*v['trio'][t]+.15*v['duo'][t]) for t,p in ref.items()}
    pa=a['boat']+a['follow']
    route=max((t for t in sorted(ref) if t[:2]==pa),key=ref.get)
    alt=follow(ref,b)
    fav=next((t for t in base if t[0]==b),'---')
    second={'slot':fav,'joint':max((t for t in sorted(ref) if t[0]==b),key=ref.get),
            'sum':alt,'market':follow(book,b),'pools':follow(blend,b),'move':alt if b!=pa[0] else route}
    # Keep the first seven slots via a single contest for one slot.
    # A shared lead is necessary to spend the late slot on the runner's reverse.
    def reverse(t):return t[1]+t[0]+t[2]
    def flip(t):return t[0]+t[2]+t[1]
    def pick(pool,floor,source=ref):
        candidates=[t for t in sorted(set(pool)-set(base)) if source[t]>=source[base[-1]]*floor]
        return base[:-1]+[max(candidates,key=source.get)] if candidates else base
    changes={'base':base}
    head=pa[0]
    missing=all(t[0]!=head for t in base)
    reverse1=[reverse(t) for t in base if t[1]==head and t[0]==pa[1]]
    reverse2=[flip(t) for t in base if t[0]==b]
    changes['cover']=pick([route],0) if missing else base
    changes['reverse12']=pick(reverse1,.70)
    changes['reverse23']=pick(reverse2,.85)
    changes['runner']=pick([alt],.80)
    changes['switch']=pick([route],.80) if a['prob']>=.10 else base
    changes['mainPair']=pick([alt],0) if not any(t[:2]==alt[:2] for t in base) else base
    # Protect all existing first-two prefixes. Only replace one redundant third position.
    repeated=Counter(t[:2] for t in base)
    options=[(ref[t]-ref[u],t,j) for j,u in enumerate(base[:6]) if repeated[u[:2]]>1
             for t in ref if t not in base and t[:2]==u[:2] and ref[t]>ref[u]]
    changes['redundant']=base
    if options:
        _,t,j=max(options)
        changes['redundant']=base[:j]+[t]+base[j+1:]
    for name,proposed in changes.items():
        assert len(proposed)==len(set(proposed))==8 and len(set(proposed)-set(base))<=1
    return changes,second

def compare():
    rows,data=load()
    locked=[propose(base,q,data[d+'/'+k]) for d,k,base,q,_,_ in rows]
    print('PAIRED',digest(locked))
    tally=defaultdict(Counter)
    for (d,k,base,q,_,y),(_,selection) in zip(rows,locked):
        if not racers(y) or not y.get('style'):continue
        w=y['w']
        b=scenario(q['f'],q['a'])
        ismain=(b['boat'],b['move'])==(w[0],y['style'])
        for tag in bytime(d):
            pop=tally[tag]
            pop.update(n=1,main=ismain,first=w[0]==b['boat'],slot=selection['slot']!='---')
            for name,t in selection.items():
                pop[name+'2']+=t[:2]==w[:2]
                pop[name+'3']+=t==w
                pop[name+'m']+=ismain and t[:2]==w[:2]
    for tag,c in tally.items():print('TRACK',tag,c['n'],c['main'],c['first'],c['slot'],
              *(f"{name}={c[name+'2']}/{c[name+'3']}/{c[name+'m']}" for name in selection))
    def policy(base,q,grid):
        changes,_=propose(base,q,grid)
        return changes,{'fixed':(q['a']['boat'],q['a']['move'])}
    workflow(rows,data,policy)
if __name__=='__main__':compare()
