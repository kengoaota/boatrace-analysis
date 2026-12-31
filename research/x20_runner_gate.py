"""Apply a guard to same-winner exchanges, then test how much the fitted ordering adds."""
from collections import Counter
from x20_runner_source import check,flip
from x20_runner_rules import choose,options,replace,select

LABELS = ("base","within","inside","outside","retry","match","unfitted","agree","strict","close","twice")

def inside(c,line):
    return c if c and c["add"][0]==line[0] else None

def apply_two(a,c,pool):
    if not c:
        return a[:]
    first = replace(a,c)
    used = {c["drop"],c["add"],c["seed"]}
    more = [z for z in pool if not used.intersection((z["drop"],z["seed"],z["add"]))]
    return replace(first,select(more,"within"))

def choose_more(r,pr,q,q0):
    baseline = choose(r,pr,q,q0)
    a = r["base"]
    line = r["p"]["line"]
    pool = options(a,r,pr,q)
    top = select(pool,"within")
    keep = inside(top,line)
    # The order fit changes the split but not the probability of the unordered pair.
    unfit = {t:(pr[t]+pr[flip(t)])*q0[t] for t in pr}
    oldpool = options(a,r,unfit,q0)
    natural = select(oldpool,"within")
    reference = inside(natural,line)
    explicit = select([c for c in pool if inside(c,line)],"within")
    st = dict(zip(line,r["p"]["start"]))
    near = (keep is not None and (r["p"]["ex"] or r["p"]["card"]) and
            abs(st[keep["seed"][1]]-st[keep["seed"][2]])<=.02000001)
    picks = dict(base=a,within=replace(a,top),inside=replace(a,keep),
                 outside=replace(a,top if not keep else None),retry=replace(a,explicit),
                 match=replace(a,natural),unfitted=replace(a,reference),
                 agree=replace(a,keep if keep and reference and
                               (keep["add"],keep["drop"])==(reference["add"],reference["drop"]) else None),
                 strict=replace(a,keep if keep and keep["ratio"]>=1 else None),
                 close=replace(a,keep if near else None),twice=apply_two(a,top,pool))
    assert picks["within"]==baseline["picks"]["within"]
    for m,b in picks.items():
        check(b)
        assert Counter(z[0] for z in b)==Counter(z[0] for z in a)
        assert len(set(b)-set(a))<=(2 if m=="twice" else 1)
        assert all(t in b for t in a if flip(t) in a)
        assert all(flip(t) in b for t in set(b)-set(a))
    return baseline,dict(picks=picks,exchange=keep,choice=top)

def save(inputs,truth,parent):
    from x20_runner_model import freeze
    from x20_scene_source import digest,LAST
    paired,audit,weights = freeze(inputs,truth,choose_more)
    old,new = {},{}
    for d,day in paired.items():
        old[d] = {k:t[0] for k,t in day.items()}
        new[d] = {k:t[1] for k,t in day.items()}
        audit[d].update(ledger=digest(new[d]),prior=digest(old[d]))
    assert digest({d:day for d,day in old.items() if d<=LAST})==parent
    return old,new,audit,weights
