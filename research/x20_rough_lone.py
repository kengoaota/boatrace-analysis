"""One original ticket, two available slots. Comparisons cannot increase total stake."""
from x20_rough_mix import mix
from x20_rough_choice import market

NAMES=('cap3','tri','lone','loneLow','loneHigh','loneThin','outside','outsideDirect','outsideMass','outsideThird','pairedThird')

def portfolios(base,reverse,book,pairs,third):
    if not base or not reverse or not pairs or not third:return {}
    info=market(book)
    if not info or info[3]<15:return {}
    assert 1<=len(base)<=3 and len(set(reverse))==len(reverse)==3
    cap=mix(base,reverse,base)['cap3']
    q=dict.fromkeys(NAMES,cap)
    q['tri']=reverse
    if len(base)!=1:return q
    q['lone']=reverse
    q['loneLow' if book[base[0]]<30 else 'loneHigh']=reverse
    if info[2]<=3:q['loneThin']=reverse
    # Use a single ticket outside the five reversed pairs in place of the lone base.
    # Keep the first two reversals fixed in these comparisons.
    fixed=reverse[:2]
    outside=[p for p,v in book.items() if v>=30 and p[1]+p[0] not in pairs and p not in fixed]
    if outside:
        mass={}
        for p,v in book.items():mass[p[:2]]=mass.get(p[:2],0.)+1/v
        def rank(key):return fixed+[min(outside,key=lambda p:(key(p),book[p],p))]
        q['outside']=rank(lambda p:p[2] not in third)
        q['outsideDirect']=rank(lambda p:(p[:2] not in pairs,p[2] not in third))
        q['outsideMass']=rank(lambda p:(p[2] not in third,-mass[p[:2]]))
        q['outsideThird']=rank(lambda p:p[2]!=third[0])
    # Opposite of spreading: cover the other third on the best reversal, if valid.
    first=next(t for t in reverse if t not in base)
    sibling=[p for p,v in book.items() if p[:2]==first[:2] and p[2] in third and v>=30 and p not in base+[first]]
    if sibling:q['pairedThird']=base+[first,min(sibling,key=lambda p:(book[p],p))]
    assert all(len(set(v))==len(v)==3 and set(v)<=set(book) for v in q.values())
    return q
