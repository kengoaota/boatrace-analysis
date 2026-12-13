def position_shadow(row,quotes):
    """Research-only two-ticket selections from the same pre-cutoff quotes."""
    if __package__:
        from .x20_position_market import T
    else:
        from x20_position_market import T
    import math
    from collections import defaultdict
    mass=defaultdict(float)
    inv=[1/v for v in quotes]
    total=sum(inv)
    for t,v in zip(T,inv):
        for j,lane in enumerate(t):
            mass[j,lane]+=v/total
    scores=[math.sqrt(q*math.prod(mass[j,lane] for j,lane in enumerate(t)))
            for q,t in zip(row['probabilities'],T)]
    out={}
    for name,(lo,hi) in (('100_plus',(100,math.inf)),('50_100',(50,100))):
        ids=sorted((i for i,v in enumerate(quotes) if lo<=v<hi),key=lambda i:(-scores[i],i))
        if len(ids)<2:continue
        first,second=ids[:2]
        if name=='50_100':
            second=next((i for i in ids if T[i][0]!=T[first][0]),second)
        out[name]=dict(status='saved',points=2,tickets=[
            dict(combination=T[i],odds=quotes[i]) for i in (first,second)])
    return dict(policy='position-shadow-v1',bands=out)


