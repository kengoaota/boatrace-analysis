"""Research only. From 2026-12-31 log popularity dispersion after the core evaluations.
No stakes, ticket edits, forecast backfill, publisher calls or review_signal changes.
"""
from collections import defaultdict
import hashlib,json
from x20_rank_features import ordered,TRIPLES,BANDS

START='2026-12-31'
CURRENT='third_place_marginal_fallback'

def market(book):
    a=ordered(book,TRIPLES)
    if not a:return None
    low=book[a[0]]
    share=sum(1/book[t] for t in a[:10])/sum(1/book[t] for t in a)
    floor=low>=15
    return dict(low=low,share=share,floor=floor,extra=not floor and share<=.35,
                union=floor or share<=.35,control=low>=12,concentrated=share>.50)

def pct(x,n):return round(100*x/n,2) if n else None
def risk(rows):
    z=[e for e in rows if e['pay'] is not None]
    n=len(z);h=sum(e['pay']>=3000 for e in z);l=sum(e['pay']>=10000 for e in z)
    return [n,h,pct(h,n),l,pct(l,n)]
def equal_volume(g):
    # Diagnostic after the day ends. It needs today's number of alerts.
    # Never use this as a live rule or to choose a race before the deadline.
    by=defaultdict(list)
    for r in g:
        if r['market'] and not r['market']['floor']:by[r['day']].append(r)
    chosen=[];new=[];same=0
    for rows in by.values():
        n=sum(r['market']['extra'] for r in rows)
        top=sorted(rows,key=lambda r:(-r['market']['low'],r['k']))[:n]
        chosen.extend(top)
        new.extend(r for r in rows if r['market']['extra'])
        same+=sum(r['market']['extra'] for r in top)
    return dict(each=len(chosen),both=same,extra=risk(new),byMinimum=risk(chosen))

def summarize(g):
    a=[r for r in g if r['market']]
    u=[r for r in g if not r['market']]
    eligible=risk(a)
    out=dict(total=len(g),pending=sum(r['pay'] is None for r in g),missingBook=len(u),
             missingBookHigh=risk(u)[1],known=eligible)
    for k in ('floor','extra','union','control','concentrated'):
        rows=[e for e in a if e['market'][k]]
        info=risk(rows)
        out[k]=info+[pct(info[1],eligible[1])]
    for k,l,h in [('mid',3000,10000),('large',10000,float('inf'))]:
        w=[r['rank'] for r in a if r['rank'] and l<=r['pay']<h]
        out[k]=[sum(lo<=v<=hi for v in w) for lo,hi in BANDS]
    out["matchedAfterClose"]=equal_volume(a)
    return out
def digest(a):return hashlib.sha256(json.dumps(sorted(a),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def forward(rows,sources,emit):
    days=defaultdict(list)
    for e,p,arm in rows:
        d=e['day']
        if d<START:continue
        k=e['k'];m=e['minute'];src=sources[d,k];obs=src['windows'][str(m)]
        assert m in (8,5) and obs['decision']==e['decision']==src['cut']-60*m
        book=obs.get('od3')
        x=market(book)
        # Hash signals independently of any payoff data.
        pay=e.get('pay') if e.get('w') in TRIPLES and (e.get('pay') or 0)>0 else None
        r=ordered(book,TRIPLES).index(e['w'])+1 if pay and x else None
        days[d].append(dict(day=d,k=k,m=m,market=x,pay=pay,rank=r,current=e.get('source')==CURRENT))
    allrows=[]
    for d,g in sorted(days.items()):
        assert len(g)==len({e['k'] for e in g})
        emit('popularityHash_'+d,digest([[e['k'],e['m'],e['market']] for e in g]))
        emit('popularitySettledHash_'+d,digest([[e['k'],e['pay'],e['rank']] for e in g]))
        emit('popularity_'+d,summarize(g))
        allrows.extend(g)
    if allrows:
        emit('popularity_since_20261231',summarize(allrows))
        emit('popularity_current_since_20261231',summarize([e for e in allrows if e['current']]))
