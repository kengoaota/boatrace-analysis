"""Checks prompted by the matched, historical prefix experiment. Exploratory only."""
def second_options(core,ref,extra,price,prob):
    book=price or {}
    held={p[:2] for p in core}
    old=next((p for p in ref if p[:2] not in held),None)
    pick=None;fav=None;pool=[]
    if old and book.get(old,0)>=30:
        pool=[p for p in book if p[0]==old[0] and p[2]==old[2] and p[:2] not in held and book[p]>=30]
        assert old in pool
        pick=min(pool,key=lambda p:(-prob[p],p))
        fav=min(pool,key=lambda p:(book[p],p))
    changed=bool(pick and pick!=old)
    out={}
    for k,choice in {
        'prior':old if pick else None,
        'second':pick,
        'favorite':fav,
        'disagree':pick if changed else None,
        'control':old if changed else None,
        'unchanged':pick if pick and not changed else None,
        'consensus':pick if pick and pick==fav else None,
        'diverge':pick if pick and pick!=fav else None,
        'bounded':pick if pick and book[pick]<100 else None,
        'shared':pick if len(pool)>1 else None,
        'isolated':pick if len(pool)==1 else None,
    }.items():
        out[k]=core+[choice] if choice else core
    out['replace']=([pick]+core[1:] if changed and core[0] not in extra else core)
    return out
