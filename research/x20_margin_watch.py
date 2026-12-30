"""Separate prospective counters. Never change original tickets, labels or review flags."""
from x20_forward_audit_v1 import digest
from x20_replay_cash import settle
from x20_stability_watch import START,CURRENT,values,compare,robust
from x20_margin_rules import alternatives

def lock(e,b,prob):
    picks=alternatives(b,e['book'],prob,e['market'])['small']
    assert picks and (picks==b or (picks==b[:-1] and e['book']=='three' and prob[b[-1]]<=1/30))
    return [e['key'],e['minute'],e['book'],e['source'],b,picks]

def summary(g):
    a=[t['new'] for t in g];b=[t['old'] for t in g]
    s=values(a)
    return dict(candidate=s,mass80=values(b),netChanges=compare(a,b),cuts=sum(t[2]!=u[2] for t,u in zip(a,b)),
        profitable=sum(t[3]>t[2] for t in a),lossOnHit=sum(0<t[4] and t[3]<t[2] for t in a),
        bothTargets=bool(s[0] and s[1]*5>=4*s[0] and s[4]>=s[3]))
def grade(batch,rows):
    h=digest(batch)
    g=[];missing=[]
    for key,m,book,source,b,x in batch:
        r=rows[key]
        if not r.get('w') or not r.get('pay2'):
            missing.append(key);continue
        g.append(dict(day=key[0],v=r['v'],minute=m,source=source,book=book,
                      new=settle(r,x),old=settle(r,b),key=key))
    return g,dict(picks=h,cash=digest([[e['key'],e['new'],e['old']] for e in g]),unpriced=missing)
def report(shadow,rows,manifest,emit):
    pool=[];full=0
    for d in sorted(shadow):
        if d<START:continue
        b=shadow[d];st=manifest[d]['stats']
        g,info=grade(b,rows)
        complete=bool(st['scheduled'] and len(g)==st['scheduled']==st['settled'])
        full+=int(complete)
        emit('margin_'+d,dict(**info,scheduled=st['scheduled'],settled=st['settled'],
          predictions=len(b),complete=complete,**summary(g)))
        pool.extend(g)
    if not pool:return
    for label,g in [('all',pool),('current',[r for r in pool if r['source']==CURRENT]),
                    ('proxy',[r for r in pool if r['book']=='three'])]:
        emit('margin_'+label+'_since_20261231',dict(fullDaysAll=full,**summary(g)))
        if full>=14 and len(g)>=1000:
            intervals=robust(g,'old',[])
            if intervals:emit('marginRobust_'+label,intervals)
