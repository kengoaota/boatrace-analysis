"""Test 2nd / 3rd order only. Eight tickets, original set of first-place boats."""
from collections import Counter
from x20_runner_source import flip,check
from x20_runner_model import key

RULES = ("base","invert","market","fit","sure","cover","within","preserve","old","value","middle","adaptive")
COVER = ("cover","within","preserve","old","value","middle")

def options(base,r,pr,q):
    """Donor must be a different ticket. Do not remove the final ticket on a lead boat."""
    heads = Counter(t[0] for t in base)
    prefixes = Counter(t[:2] for t in base)
    old = r["p"]["turn"][0]
    book = r["x"]["book"]
    candidates = []
    for t in base:
        z = flip(t)
        if z in base:
            continue
        for b in base:
            if t==b or heads[b[0]]<=1:
                continue
            candidates.append(dict(add=z,drop=b,seed=t,both=flip(b) in base,
                same=t[0]==b[0],retain=prefixes[b[:2]]>1 or b[:2]==z[:2],
                prior=t in old and z in old,ratio=pr[z]/pr[b],diff=pr[z]-pr[b],
                close=q[z],odds=book.get(z),removed=book.get(b)))
    return candidates

def select(candidates,method):
    good = []
    for c in candidates:
        if c["close"]<.33:
            continue
        if method=="cover":
            if c["ratio"]<.8:
                continue
        elif method=="within":
            if not c["same"] or c["both"] or c["ratio"]<.8:
                continue
        elif method=="preserve":
            if not c["retain"] or c["ratio"]<.8:
                continue
        elif method=="old":
            if not c["prior"] or c["ratio"]<.65:
                continue
        elif method in ("value","middle"):
            if not c["odds"] or c["ratio"]<.55:
                continue
            if method=="middle" and not 20<=c["odds"]<100:
                continue
        else:
            raise ValueError(method)
        good.append(c)
    if not good:
        return None
    def priority(c):
        if method in ("value","middle"):
            return c["ratio"]*(min(100,c["odds"])/min(100,c["removed"]))**.65
        return c["diff"]
    top = max(good,key=priority)
    if method in ("value","middle") and priority(top)<1.:
        return None
    return top

def replace(base,change):
    if not change:
        return base[:]
    return [change["add"] if t==change["drop"] else t for t in base]

def choose(r,pr,q,q0):
    a = r["base"]
    book = r["x"]["book"]
    def direct(f):
        return [flip(t) if flip(t) not in a and f(t,flip(t)) else t for t in a]
    result = dict(base=a,invert=direct(lambda t,z:True),
                  market=direct(lambda t,z:book and book[z]<book[t]),
                  fit=direct(lambda t,z:q[z]>.50),
                  sure=direct(lambda t,z:q[z]>=.55 and (not book or book[z]<=book[t])))
    candidates = options(a,r,pr,q)
    for m in COVER:
        result[m] = replace(a,select(candidates,m))
    branch = r["s"]["rule"]
    action = {"third":"within","rank":"preserve","reverse":"preserve",
              "extra_head":"middle","no_book":"old"}[branch]
    result["adaptive"] = result[action]
    for m,tickets in result.items():
        check(tickets)
        assert {t[0] for t in tickets}=={t[0] for t in a}
        if m in COVER or m=="adaptive":
            assert len(set(tickets)-set(a))<=1
    return dict(picks=result,action=action,prob={k:round(q[k],7) for k in q},
                prior={k:round(q0[k],7) for k in q0},total={k:round(pr[k],10) for k in pr})
