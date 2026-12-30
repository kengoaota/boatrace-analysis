"""Auditable race denominators. The alert predicts a high final TRIFECTA price.
That event is distinct from winning one or more tickets or collecting >=3000.
"""
from collections import Counter,defaultdict
from x20_rough_forward import predict
from x20_rough_slot_watch import select
from x20_stability_watch import spread_decision
from x20_spread_guard import score
from x20_rescue_rules import rescue
from x20_replay_cash import settle
from x20_forward_audit_v1 import digest

def frac(n,d):
    return [int(n),int(d),round(100*n/d,2) if d else None]

def independent(e,q):
    # Independently count outcomes by direct ticket membership before joining refunds.
    a,u,c=q
    if not e.get('w') or not e.get('pay') or (u and e.get('trio') is None) or (c and not e.get('pay2')):return None
    w=e['w'];ret=set(e.get('refund') or '')
    parts=[int(w in a),int(bool(e.get('trio')) and ''.join(sorted(w)) in u),int(w[:2] in c)]
    won=parts[0]*e['pay']+parts[1]*(e.get('trio') or 0)+parts[2]*(e.get('pay2') or 0)
    refund=100*(sum(bool(set(t)&ret) for t in a+c)+sum(e.get('trio')==0 or bool(set(t)&ret) for t in u))
    x=score(dict(e,void3=e.get('trio')==0),q)
    assert list(x[2:])==[100*sum(map(len,q)),won+refund,won,refund]
    return [int(won>0),won,refund,*parts,x[2]]

def check(e,p,arm,obs):
    assert obs['decision']==e['decision'] and e['minute'] in (8,5)
    signal=predict(obs.get('od3'),obs.get('pairs'),obs.get('t'))
    flag=signal['status']
    assert (flag=='alert')==bool(p)
    known=bool(e.get('w') and e.get('pay'))
    row=dict(day=e['day'],k=e['k'],v=e['v'],flag=flag,minute=e['minute'],
             high=(int(e['pay']>=3000) if known else None))
    if not p:return row
    # Construct from immutable archived plans. Check the original 3-ticket selection.
    paired=select(signal,e['protect'],obs)['pairedThird']
    assert paired==p['paired'][0]
    _,old=spread_decision(e,p,arm)
    new=rescue(obs['t'],old)['union']
    row['pay']=e.get('pay')
    row['methods']={m:independent(e,q) for m,q in
        [('paired3',(paired,[],[])),('spread',old),('rescue',new)]}
    row['min15']=signal['min15']
    return row

def count(rows):
    alerts=[r for r in rows if r['flag']=='alert']
    a=[r for r in alerts if r['high'] is not None]
    normal=[r for r in rows if r['flag']=='below_floor' and r['high'] is not None]
    unknown=[r for r in rows if r['flag'] not in ('alert','below_floor')]
    true=sum(r['high'] for r in a)
    missed=sum(r['high'] for r in normal)
    out=dict(races=len(rows),status=dict(Counter(r['flag'] for r in rows)),pendingAlert=len(alerts)-len(a),
        highGivenAlert=frac(true,len(a)),alertGivenHighKnown=frac(true,true+missed),
        highGivenNoAlert=frac(missed,len(normal)),unknownHigh=sum(r['high']==1 for r in unknown))
    for m in ('paired3','spread','rescue'):
        g=[(r,r['methods'][m]) for r in a if r['methods'][m] is not None]
        h=sum(t[0] for r,t in g)
        bet=sum(t[6] for r,t in g);paid=sum(t[1]+t[2] for r,t in g)
        n=sum(r['high'] for r,t in g)
        out[m]=dict(hitGivenAlert=frac(h,len(g)),ungraded=len(alerts)-len(g),
            hitGivenTrueAlert=frac(sum(t[0] and r['high'] for r,t in g),n),
            hitGivenFalseAlert=frac(sum(t[0] and not r['high'] for r,t in g),len(g)-n),
            ticketHitsByType=[sum(t[i] for r,t in g) for i in (3,4,5)],
            simultaneousR=sum(sum(t[3:6])>1 for r,t in g),
            refundOnlyR=sum(t[2]>0 and not t[0] for r,t in g),
            profitR=sum(t[1]+t[2]>t[6] for r,t in g),
            prizeAtLeast3000=frac(sum(t[1]>=3000 for r,t in g),len(g)),
            yen=[bet,paid,sum(t[2] for r,t in g)],roi=frac(paid,bet)[2])
    return out
def forward(rows,sources,emit):
    days=defaultdict(list)
    for e,p,arm in rows:
        if e['day']<'2026-12-31':continue
        obs=sources[e['day'],e['k']]['windows'][str(e['minute'])]
        days[e['day']].append(check(e,p,arm,obs))
    if not days:return
    pool=[]
    for d,g in sorted(days.items()):
        assert len(g)==len(set(e['k'] for e in g))
        emit('alertAudit_'+d,count(g))
        emit('alertAuditSettledHash_'+d,digest(sorted([(r['k'],r) for r in g])))
        pool.extend(g)
    emit('alertAudit_since_20261231',count(pool))
