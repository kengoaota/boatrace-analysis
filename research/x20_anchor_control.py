"""Fixed-cost diagnostic. Only frozen decision fields enter the selector."""
from x20_replay_cash import summary,settle
def plan(core,agreed,early,pairs,third,prices,prob):
    out=dict(K3=core,agree=agreed)
    for k in ('five','third','one','free','band','guard'):out[k]=agreed
    if not early or core==agreed:return out
    old=agreed[-1]
    book=prices or {}
    held={p[:2] for p in core}
    pool=[p for p,v in book.items() if v>=30 and p[:2] not in held]
    assert old in pool
    five=[p for p in pool if p[:2] in pairs]
    one=[p for p in five if p[0]=='1']
    def best(g):
        return min(g,key=lambda p:(-prob[p],p)) if g else old
    for k,g in [('five',five),('third',[p for p in five if p[2]==third]),
                ('one',one),('free',pool),('band',[p for p in one if book[p]<100]),
                ('guard',one if old[0]!='1' and all(t[0]!='1' for t in core) else [])]:
        out[k]=core+[best(g)]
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
            changed=len(change),won=sum(e['w'] in b[k] for e,b in change),
            lost=sum(e['w'] in b['agree'] for e,b in change),
            boat1=sum(len(b[k])>len(b['K3']) and b[k][-1][0]=='1' for e,b in rows))
    return result
