"""Rank equal-cost proposals from locked distributions. No ticket is settled here."""
from collections import Counter,defaultdict
from datetime import datetime
from x20_order_choice import History,initialize,features,joint
from x20_scene_focus import ranks
from x20_scene_rules import LANES
from x20_scene_source import FIRST,digest

TRI = ("base","third","follow","plain","move","reverse","wide","price","switch")
PAIR = ("base2","plain2","move2","wide2")
WIN = ("base","plain","move","switch")

def ordered(values):
    return sorted(values,key=lambda k:(-values[k],k))

def marginal(dist,length):
    out = Counter()
    for k,x in dist.items():
        out[k[:length]] += x
    return out

def keep_pairs(base,prob):
    """Reassign the third without changing any prefix or number of slots."""
    pool = defaultdict(list)
    for z in ordered(prob):
        pool[z[:2]].append(z)
    return [pool[z[:2]].pop(0) for z in base]

def swap(t):
    return t[1]+t[0]+t[2:]

def reverse(base,prob):
    pool = [swap(t) for t in base[:-1] if swap(t) not in base[:-1]]
    return base[:-1]+[max(pool,key=prob.get)] if pool else base[:]

def expand(base,prob,n):
    """At most n extra slots. At least one new lead boat if possible."""
    if n==0:
        return base[:]
    keep = base[:-n]
    heads = set(k[0] for k in keep)
    outside = [k for k in ordered(prob) if k[0] not in heads]
    if not outside:
        return base[:]
    return list(dict.fromkeys(keep+outside[:n]+base))[:len(base)]

def value(base,prob,book,n):
    """Price is a ranking signal only, capped at 100, never a payout proxy."""
    if not n or not book:
        return base[:]
    keep = base[:-n]
    factors = {k:prob[k]*min(100,book[k])**.62 for k in prob
               if prob[k]>=.32*prob[base[-1]] and k not in keep}
    return list(dict.fromkeys(keep+ordered(factors)[:n]+base))[:len(base)]

def propose(p,x,plain,move):
    base,base2 = p["turn"]
    a,b = ranks(plain)
    c,d = ranks(move)
    head0 = Counter()
    for z,wt in p["probabilities"].items():
        head0[z[0]] += wt
    head = marginal(move,1)
    conditional = {k:q*head0[k[0]]/head[k[0]] for k,q in move.items()}
    group = p["group"]
    slots = {"strong":0,"mixed":1,"open":2}[group]
    both = marginal(move,2)
    pick = dict(base=base,base2=base2,third=keep_pairs(base,move),
                follow=ordered(conditional)[:8],plain=a[:8],plain2=b[:5],
                move=c[:8],move2=d[:5],reverse=reverse(base,move) if slots else base[:],
                wide=expand(base,move,slots),wide2=expand(base2,both,int(slots>0)),
                price=value(c[:8],move,x["book"],slots))
    # A single preset mixed strategy. The auxiliary comparisons above stay separate.
    if group=="strong":
        action = "third"
        pick["switch"] = pick["third"]
    elif group=="mixed":
        trial = reverse(c[:8],move)
        if trial[-1][0]==p["counter"]["boat"] and move[trial[-1]]>=.55*move[c[7]]:
            action = "reverse"
            pick["switch"] = trial
        else:
            action = "rank"
            pick["switch"] = c[:8]
    else:
        action = "extra_head"
        pick["switch"] = expand(c[:8],move,2)
    for label,seq in pick.items():
        points,size = (5,2) if label in PAIR else (8,3)
        assert len(set(seq))==len(seq)==points
        assert all(len(set(t))==len(t)==size and set(t)<=set(LANES) for t in seq)
    return dict(picks=pick,group=group,action=action,head=ordered(head),
                pfirst={k:round(head[k],7) for k in LANES},
                market=bool(x["book"]),entry=bool(x["entry"]),ex=bool(x["ex"]),
                counter=p["counter"]["boat"]+p["counter"]["move"],
                inside=p["line"][0],m=x["m"])

def weights(models):
    return {k:[[round(b,9) for b in z.beta] for z in slots] for k,slots in models.items()}

def predict_days(data,locked,truth,distributions=None):
    """Stage each whole date before assembling settlement-dependent training rows."""
    h,models = History(),initialize()
    pending,forecasts,audit,coeff = [],{},{},{}
    for d,day in sorted(data.items()):
        dawn = datetime.fromisoformat(d+"T00:00:00+09:00").timestamp()
        later = []
        for earlier,k,y,frames in pending:
            if earlier>=d or y["known"]>=dawn:
                later.append((earlier,k,y,frames))
                continue
            h.learn(k[:2],y)
            if frames:
                for slots in models.values():
                    for i,frame in enumerate(frames):
                        slots[i].add(frame,y["w"][i])
        pending = later
        for slots in models.values():
            for m in slots:
                m.finish()
        saved = {}
        if d>=FIRST:
            n = models["move"][0].n
            assert all(m.n==n for slots in models.values() for m in slots)
            coeff[d] = weights(models)
            forecasts[d] = {}
            for k,p in sorted(locked[d].items()):
                x = day[k][0]
                frames = features(h,k[:2],x,p)
                saved[k] = frames
                plain,move = [joint(models[t],frames) for t in ("plain","move")]
                forecasts[d][k] = propose(p,x,plain,move)
                if distributions is not None:
                    distributions[d,k] = (plain,move)
            audit[d] = dict(training=n,history=h.n,weights=digest(coeff[d]),ledger=digest(forecasts[d]),
                            scheduled=len(day),available=len(forecasts[d]))
        # Do not reveal any outcome from d until all races on d are frozen.
        for k,y in sorted(truth[d].items()):
            if not y.get("known") or not y.get("w") or y.get("refund"):
                continue
            frames = [saved[k][y["w"][:i]] for i in range(3)] if k in saved else None
            pending.append((d,k,y,frames))
    return forecasts,audit,coeff
