"""Fixed-cost diagnostic. Only frozen decision fields enter the selector."""
from x20_replay_cash import summary,settle
def plan(core,agreed,early,pairs,third,prices,prob):
    out=dict(K3=core,agree=agreed)
    for k in ('wide','protect','reverse','balance','market','same3','diverse'):out[k]=agreed
    if not early or core==agreed:return out
    old=agreed[-1]
    book=prices or {}
    held={p[:2] for p in core}
    pool=[p for p,v in book.items() if v>=30 and p[:2] not in held]
    assert old in pool
    def best(g):
        return min(g,key=lambda p:(-prob[p],p)) if g else old
    if any(p[0]=='1' for p in pairs):return out
    wide=best(pool)
    for k,new in dict(wide=wide,protect=old if book[old]>=100 else wide,
        reverse=old if old[1]=='1' else wide,
        balance=min(pool,key=lambda p:(-prob[p]*book[p]**.5,p)),
        market=min(pool,key=lambda p:(book[p],p)),
        same3=best([p for p in pool if p[2]==third]),
        diverse=best([p for p in pool if p[0] not in {t[0] for t in core}])).items():
        out[k]=core+[new]
        assert len(set(out[k]))==len(agreed)
    return out

def metrics(rows):
    if not rows:return {}
    result={}
    for k in rows[0][1]:
        data=[settle(e,b[k]) for e,b in rows]
        a=summary(data)
        prizes=sorted([x[4] for x in data],reverse=True)
        extra=[settle(e,b[k][len(b['K3']):]) for e,b in rows if len(b[k])>len(b['K3'])]
        q=summary(extra)
        change=[(e,b) for e,b in rows if b[k]!=b['agree']]
        result[k]=dict(total=a,zero10=round(100*(a[4]-sum(prizes[:10]))/a[3],2),
            high=sum(x[4]>=3000 for x in data),extra=q,zero1=q[5]-max((x[4] for x in extra),default=0),
            changed=len(change),won=sum(e['w'] in b[k] and e['w'] not in b['agree'] for e,b in change),
            lost=sum(e['w'] in b['agree'] and e['w'] not in b[k] for e,b in change),
            boat1=sum(len(b[k])>len(b['K3']) and b[k][-1][0]=='1' for e,b in rows))
    return result
