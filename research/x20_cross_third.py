"""Can a wider third behind the new predicted pair help? Always eight, retain settled losses."""
from collections import Counter,defaultdict
from math import exp
from x20_cross_rules import factors
from x20_prior_scenario import scenario
from x20_cross_runner import runner,complete
from x20_cross_input import load,digest,racers,settle,summary
from x20_cross_trial import bytime

def propose(base,q,grids):
    s=scenario(q['f'],q['a'])
    r=runner(s,q['a'],q['dist'])
    pair=s['boat']+r['boat']
    ref=q['dist']
    price,v=factors(q,grids)
    options=[t for t in sorted(ref) if t.startswith(pair) and t not in base]
    removable=[i for i,t in enumerate(base) if i>=5 and not t.startswith(pair)]
    def extend(score,threshold):
        if not removable or not options:return base
        # Protect existing coverage of the chosen pair. Never remove one of its thirds.
        add=max(options,key=score.get)
        i=min(removable,key=lambda j:score[base[j]])
        if score[add]<threshold*score[base[i]]:return base
        return base[:i]+[add]+base[i+1:]
    support={t:p*exp(.35*v['trio'][t]) for t,p in ref.items()}
    methods=dict(base=base,extra=extend(ref,0),protected=extend(ref,.85),
                 prior=extend(ref,1.),odds=extend(price,.85) if q['x']['book'] else base,
                 trio=extend(support,.85) if 'trio' in grids else base)
    for group in methods.values():
        assert len(group)==len(set(group))==8 and len(set(group)-set(base))<=1
        assert all(t[:2]==pair for t in set(group)-set(base))
        assert not any(t.startswith(pair) for t in set(base)-set(group))
    return s,r,methods

def run():
    rows,data=load()
    locked=[propose(base,q,data[d+'/'+k]) for d,k,base,q,_,_ in rows]
    print('THIRD-LOCK',digest(locked))
    costs=defaultdict(list)
    diff=defaultdict(Counter)
    groups=defaultdict(Counter)
    for (d,k,base,q,_,y),(s,r,methods) in zip(rows,locked):
        if not y.get('w'):continue
        event=dict(y,day=d,v=k[:2])
        good=racers(y) and y.get('style') and complete(s,r,y['w'],y['style'])
        for tag in bytime(d):
            t=groups[tag]
            if good:
                t['n']+=1
                t['thirdMiss']+=y['w'] not in base
                n=sum(u[:2]==y['w'][:2] for u in base)
                t['covered'+str(n)]+=1
                t['miss'+str(n)]+=y['w'] not in base
            for label,tickets in methods.items():
                c=diff[tag,label]
                hit=y['w'] in tickets
                had=y['w'] in base
                c['changed']+=tickets!=base
                c['new']+=hit and not had
                c['saved']+=int(bool(good and hit and not had))
                c['lost']+=had and not hit
                costs[tag,label].append(settle(event,tickets))
    assert groups['dec']['n']==870 and groups['dec']['thirdMiss']==75
    for tag,z in groups.items():print('HEAD',tag,dict(z))
    for (tag,label),bag in costs.items():
        z=diff[tag,label]
        n,h,rate,stake,gross,profit,roi,trim,*_=summary(bag)
        print('THIRD',tag,label,n,h,rate,roi,trim,profit,*(z[f] for f in ('changed','new','saved','lost')))
if __name__=='__main__':run()
