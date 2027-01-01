"""Fixed eight-slot alternatives. No outcomes or result labels accepted."""
from collections import Counter
from x20_flow_model import marginal,M,E,S,Z
from x20_prior_scenario import scenario
from x20_cross_runner import runner

NAMES=['base','weak2','weak23','course','sweep','off','combined','single','five']
def make(base,q,ip,distances,styles):
    line=q['line']
    i=line[0]
    original=q['dist']
    head=marginal(original,1)
    hot=max(line[1:],key=lambda a:head[a]*styles[a][M])
    prob=head[hot]*styles[hot][M]
    charge=prob>=.1
    weak=ip<.4
    pool=distances['joint']
    risk=sum(p for t,p in sorted(pool.items()) if i not in t)
    off=risk>=.30
    plan=scenario(q['f'],q['a'])
    a=plan['boat']
    old=runner(plan,q['a'],original)['boat']
    full=Counter(t[:2] for t in base)
    heads=Counter(t[0] for t in base)
    def adjust(weights,mode):
        # Preserve first two picks. One swap at most. Protect the last
        # representation of each first place even for a new winning course.
        competitors=[]
        pairs=marginal(weights,2)
        for t,p in sorted(weights.items()):
            if t in base:continue
            if mode=='sweep' and not (t[0]==hot and line.index(t[1])>line.index(hot)):continue
            if mode=='off' and i in t:continue
            if mode=='spread' and full[t[:2]]:continue
            for j,u in enumerate(base[2:],2):
                if t[0]!=u[0] and (mode not in ('sweep','off') or heads[u[0]]<2):continue
                if mode in ('sweep','off','spread') and full[u[:2]]<2:continue
                if mode=='off' and i not in u:continue
                if mode=='third' and t[:2]!=u[:2]:continue
                ratio=p/weights[u]
                if mode=='single' or mode=='third':
                    if ratio<=1:continue
                    score=p-weights[u]
                else:
                    if ratio<.80:continue
                    score=p-weights[u]+(.22*pairs[t[:2]] if not full[t[:2]] else 0)
                    if score<=0:continue
                competitors.append((round(score,13),j,t))
        if not competitors:return base
        _,j,t=max(competitors)
        return base[:j]+[t]+base[j+1:]
    single=adjust(pool,'single')
    weak2=adjust(distances['second'],'spread') if weak else base
    weak23=adjust(pool,'spread') if weak else base
    course=adjust(distances['prior'],'spread') if weak else base
    sweep=adjust(pool,'sweep') if charge else base
    collapse=adjust(pool,'off') if off else base
    if charge and sweep!=base:joint=sweep
    elif off and collapse!=base:joint=collapse
    elif weak:joint=weak23
    elif a==i:joint=adjust(pool,'third')
    else:joint=single
    mode='off' if off else M if charge else plan['move'] if not weak else q['a']['move']
    if mode=='off':five=collapse
    elif mode==M:five=adjust(pool,'sweep')
    elif mode==S:five=adjust(distances['second'],'spread')
    elif mode==Z:five=adjust(pool,'spread')
    else:five=adjust(pool,'third')
    candidates=dict(base=base,weak2=weak2,weak23=weak23,course=course,sweep=sweep,
                    off=collapse,combined=joint,single=single,five=five)
    for new in candidates.values():
        assert len(new)==len(set(new))==8 and len(set(new)-set(base))<=1
        assert set(heads)<=set(t[0] for t in new)
    def choose(dist,head):
        p=marginal(dist,2)
        choose=max((t for t in p if t[0]==head),key=p.get)
        return choose
    # Single forecast: preserve the official main scenario and compare its second.
    mains=[a+old]+[choose(dist,a) for dist in [original,distances['prior'],distances['second'],pool]]
    heads2={b:[choose(dist,b)[1] for dist in (original,pool)] for b in line}
    heads3={b:[max((t for t in sorted(original) if t[:2]==b),key=dist.get)[2] for dist in (original,pool)] for b in marginal(original,2)}
    return candidates,dict(hot=charge,off=off,mode=mode,mains=mains,style=plan['move'],second=heads2,third=heads3)
