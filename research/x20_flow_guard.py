"""Second-stage diagnostics. Frozen before looking at these comparisons. Advisory only."""
from collections import Counter
from x20_turn_model import E,M,S,Z
from x20_flow_model import marginal

NAMES=['base','same3','same3safe','prefix','open','route','routeSafe','confirm']

def make(base,q,ip,pools,styles):
    line=q['line']
    first=line[0]
    dist=q['dist']
    market=q['x']['book']
    joint=pools['joint']
    heads=marginal(joint,1)
    pairs=marginal(joint,2)
    n2=Counter(t[:2] for t in base)
    n1=Counter(t[0] for t in base)
    risk=sum(p for t,p in sorted(joint.items()) if first not in t)
    outside={m:sum(heads[a]*styles[a][m] for a in line[1:]) for m in (M,S,Z)}
    branch='off' if risk>=.30 else E if ip>=.60 else max(outside,key=outside.get)
    threat=max(line[1:],key=lambda a:heads[a]*styles[a].get(branch,0.))
    # Each rule can change at most one ticket. No outcome, refund or realized odds enter this function.
    proposals={n:[] for n in NAMES}
    def save(key,score,j,t):
        if score>0:proposals[key].append((round(score,12),j,t))
    for t,v in joint.items():
        if t in base:continue
        a,b,c=t
        for j in range(2,len(base)):
            u=base[j]
            keep=n1[u[0]]>1 or a==u[0]
            redundant=n2[u[:2]]>1
            same=t[:2]==u[:2]
            delta=v-joint[u]
            if same:save('same3',delta,j,t)
            if not market:continue
            # Avoid extrapolating large prices. Cap the quoted multiple but retain raw returns in scoring.
            def value(weights):
                return weights[t]*min(market[t],50.)-weights[u]*min(market[u],50.)
            ev=value(joint)
            if ev<=0:continue
            if same:save('same3safe',delta,j,t)
            if not keep:continue
            if redundant and ip<.4 and a==u[0] and not n2[t[:2]]:
                gain=delta+.18*pairs[t[:2]]
                save('prefix',gain,j,t)
            if redundant and ip<.6 and not n1[a] and delta>0:
                save('open',delta,j,t)
            # Main comparator: agreement at both the raw and conditional expected return levels.
            if delta>0 and dist[t]>dist[u] and value(dist)>0:
                save('confirm',delta,j,t)
            if branch==E:ok=same and a==first
            elif branch=='off':ok=redundant and first not in t and first in u
            elif branch==S:ok=redundant and a==threat and b==first
            elif branch==M:ok=redundant and a==threat and line.index(b)>line.index(a)
            else:ok=redundant and a==threat and first in (b,c)
            if not ok:continue
            merit=delta+(.12*pairs[t[:2]] if not n2[t[:2]] else 0)
            if v>=.9*joint[u]:save('route',merit,j,t)
            if delta>0 and value(dist)>0:save('routeSafe',delta,j,t)
    result={}
    for name,options in proposals.items():
        if not options:result[name]=base
        else:
            _,j,t=max(options)
            result[name]=base[:j]+[t]+base[j+1:]
        new=result[name]
        assert len(new)==len(set(new))==8 and set(n1)<=set(t[0] for t in new)
        assert len(set(new)-set(base))<=1
    return result,branch

def second_pass():
    import x20_flow_eval as ev
    from x20_flow_rules import make as original
    from x20_flow_inputs import DAY,slate,fetch
    from x20_scene_source import digest
    counts=Counter()
    live={k:(b,q,ip) for _,k,b,q,info,_,ip in fetch('jan.gz') if q and not q['x']['entry']}
    checked=set()
    for d,k,b,q,info,_ in slate():
        if d!=DAY or k not in live:continue
        checked.add(k)
        assert b==live[k][0]
        if info and q['x']['entry']:
            counts['recovered']+=1
            counts['changed_time']+=bool(info.get('revised'))
            counts['median_st']+=bool(info.get('st'))
    print('CARDS',len(live),len(checked),dict(counts),flush=True)
    def both(b,q,ip,pools,styles):
        old,meta=original(b,q,ip,pools,styles)
        alternatives,mode=make(b,q,ip,pools,styles)
        return dict(old,**alternatives),dict(meta,newmode=mode)
    ev.make=both
    ev.NAMES=list(dict.fromkeys(ev.NAMES+NAMES))  # identical fallback for five-starter rows in both passes
    decisions=ev.replay()
    # Verify the entire initial run reproduced before reporting the second pass.
    from x20_flow_rules import NAMES as initial
    stages=Counter()
    labels=Counter()
    grade=Counter()
    weather=Counter()
    alternative=Counter()
    for d,k,ip,plans,meta,y in decisions:
        group='dec' if d<DAY else 'jan'
        if meta:
            g=meta['newmode']
            if d<DAY:
                labels[g]+=1
                for name in ('route','routeSafe'):
                    alternative[g,name]+=plans[name]!=plans['base']
            meta['mode']=g
        for name in initial:
            r=ev.settle(dict(y,day=d,v=k[:2]),plans[name])
            grade[group,name]+=r[3]-r[2]
        for name in NAMES:
            w=y['w']
            z=plans[name]
            if ip is not None and ip<.4:stages[group,name,ev.depth(z,w)]+=1
        for name in set(plans)-set(NAMES):del plans[name]
    assert [grade['dec',n] for n in initial]==[-622040,-640650,-646060,-646490,-642810,-634070,-670610,-718170,-657280]
    print('MATCHED',dict(labels),[(m,alternative[m,'route'],alternative[m,'routeSafe']) for m in labels])
    for name in NAMES:print('LOSSES',name,*(stages['dec',name,i] for i in range(4)))
    ev.NAMES=NAMES
    ev.report(decisions)

if __name__=='__main__':second_pass()
