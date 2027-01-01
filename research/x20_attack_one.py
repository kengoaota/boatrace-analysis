"""Choose a single outside winning boat AND maneuver, before observing the result."""
from collections import Counter
from x20_turn_model import M,S,Z

VERSION="one-attack-v1"

def rank_attack(f,dist,past,venue):
    line=f['line']
    rows=f['rows']
    course={u:i for i,u in enumerate(line,1)}
    def probability(a,m):
        return rows[a]['win']*rows[a]['moves']['player'][m]
    choices=[]
    for m in (M,S,Z):
        a=max(line[1:],key=lambda t:probability(t,m))
        choices.append((a,m,probability(a,m)))
    choices.sort(key=lambda z:-z[2])
    a,m,p=choices[0]
    base,trail=Counter(),Counter()
    for t,q in sorted(dist.items()):
        if t[0]!=a:continue
        b,c=t[1:]
        base[b]+=q
        ratio=past.trail_ratio(venue,course[a],course[b],course[c],m) if course[a]<=5 else 1.
        trail[b]+=q*ratio
    following=max(trail,key=trail.get)
    plan=dict(version=VERSION,boat=a,move=m,prob=round(p,7),follow=following,
              paths=[[b,s,round(q,7)] for b,s,q in choices])
    return plan,max(base,key=base.get)
