"""Research candidates using only as-of race inputs. No race result or stake feedback."""
from x20_skip_control import tail
from x20_skip_model import probability

def market(book):
    mass=tail(book)
    if mass is None:return None
    # Reduce discontinuities for combinations within 20% of 30x.
    smooth=sum(max(0,min(1,(p-24)/12))/p for p in book.values())/sum(1/p for p in book.values())
    return (mass,smooth,sum(v<30 for v in book.values()),min(book.values()))

def classify(w,profile,models):
    """Unscored is None. M requires both inputs, P uses the full market sample."""
    a=b=None
    if profile is not None:
        raw,smooth,n,low=profile
        if w is not None:a=probability(models['daily'],[raw])
        b=probability(models['priceOnly'],[raw])
    ge=lambda x,t:None if x is None else x>=t
    either=lambda *x:None if all(z is None for z in x) else True in x
    W,H,M,P=ge(w,.55),ge(w,.65),ge(a,.65),ge(b,.65)
    # Backfill uses exactly one available model, not the most bullish one.
    fill=next((x for x in (M,P,H) if x is not None),None)
    smooth85,thin,flat=(None,)*3 if profile is None else (smooth>=.85,n<=3,low>=15)
    return dict(W=W,H=H,M=M,P=P,backfill=fill,union=either(M,H,P),broad=either(W,M,P),
        confirmed=None if a is None else M or (W and a>=.60),
        both=None if a is None else H and M,soft=smooth85,thin=thin,flat=flat,
        wide=either(M,P,thin),P55=ge(b,.55),P60=ge(b,.60),
        bothInputs=None if a is None else (H or M))

def candidates(book,pairs,third,od2):
    """Three-boat ordered combinations. Rank five to audit prefixes of 1, 3 and 5."""
    if tail(book) is None:return {}
    pool=[p for p,v in book.items() if v>=30]
    if len(pool)<5:return {}
    pairs=set(pairs or []);third=set(third or [])
    mass={}
    for p,v in book.items():mass[p[:2]]=mass.get(p[:2],0.)+1/v
    def by(key):return sorted(pool,key=lambda p:(key(p),book[p],p))[:5]
    # Controls and common ticket budget; no expansion of the main WATCH methods.
    out=dict(low=by(lambda p:book[p]),x20=by(lambda p:p[:2] not in pairs),
        third=by(lambda p:p[2] not in third),
        mirror=by(lambda p:(p[1]+p[0] not in pairs,p[2] not in third)),
        joint=by(lambda p:(p[:2] not in pairs,p[2] not in third)),
        balance=by(lambda p:book[p]/(1.5 if p[:2] in pairs else 1)/(1.25 if p[2] in third else 1)))
    # Replace the market's marginal pair share by its geometric mean with exacta prices.
    if od2 and set(od2)==set(mass):
        out['bridge']=by(lambda p:book[p]*(od2[p[:2]]*mass[p[:2]])**.5)
    for picks in out.values():
        assert len(set(picks))==5 and all(book[p]>=30 for p in picks)
    return out
