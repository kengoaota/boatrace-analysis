"""Exploration only, frozen Dec 9-29. No forward gate or publisher calls."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import gzip,json
import x20_forward_loop as f
from x20_skip_lab import collect
from x20_rough_forward import predict,CURRENT
from x20_rough_lone import portfolios
from x20_replay_cash import settle,summary,check_cash
from x20_skip_control import tail
from x20_forward_audit_v1 import digest
from x20_rough_mix import metrics
w=f.w
methods='paired model newLead newLeadMarket newLeadBlend outsideBoat reuseBoat vote minority'.split()
exact='train10 market10 blend10 blend12'.split()
def make(base,book,prob,pool,third):
    out={m:base for m in methods}
    # Keep the principal and the first backup. Only the final flexible slot is tested.
    if len(pool)>=3:return out
    held=base[:2]
    drivers={x[0] for x in held}
    eligible=[p for p,v in book.items() if v>=30 and p not in held]
    fresh=[p for p in eligible if p[0] not in drivers]
    mass=Counter()
    for p,v in book.items():mass[p[0]]+=1/v
    def pick(name,opts,key):
        if opts:out[name]=held+[min(opts,key=lambda t:(-key(t),book[t],t))]
    blend=lambda t:prob[t]/book[t]
    pick('model',eligible,lambda t:prob[t])
    pick('newLead',fresh,lambda t:prob[t])
    pick('newLeadMarket',fresh,lambda t:1/book[t])
    pick('newLeadBlend',fresh,blend)
    pick('outsideBoat',[p for p in fresh if p[0] not in held[0]],blend)
    pick('reuseBoat',[p for p in fresh if p[0] in held[0]],blend)
    # Vote for the uncovered winner with greatest total market mass, then choose conditional order.
    if fresh:
        driver=min({p[0] for p in fresh},key=lambda i:(-mass[i],i))
        pick('vote',[p for p in fresh if p[0]==driver],blend)
        pick('minority',[p for p in fresh if p[2] in third],lambda t:prob[t]*book[t]**.5)
    assert all(len(set(v))==len(v)==3 and v[:len(pool)]==pool for v in out.values())
    return out
def capture(obs,kind,pred,e):
    collect(obs,kind,pred,e)
    if not e.get('ref'):return
    book=obs['od3'];pairs=obs['pairs'];third=obs['t']
    b=predict(book,pairs,third)
    e['flag']=b['status']
    if e['flag']=='alert':
        base=portfolios(e['protect'],b['picks'],book,pairs,third)['pairedThird']
        choices=make(base,book,pred[2],e['protect'],third)
    else:choices={m:e['protect'] for m in methods}
    e['q']=choices
    prob=pred[1]
    order=sorted(prob,key=lambda t:(-prob[t],t))
    market=Counter()
    if tail(book) is not None:
        for p,v in book.items():market[p[:2]]+=1/v
    byprice=sorted(order,key=lambda t:-market[t]) if market else order
    mix=sorted(order,key=lambda t:-prob[t]*market[t]) if market else order
    e['q'].update(train10=order[:10],market10=byprice[:10],blend10=mix[:10],blend12=mix[:12])
def replay():
    assert check_cash() and w.checks()
    rows=w.get_rows()
    reports={}
    for d in ['2026-12-28','2026-12-29']:
        a=json.loads(Path('research/results/x20_forward_daily_'+d.replace('-','')+'.json').read_bytes())
        path=Path('forward-cache')/(d+'-'+a['live']+'-'+a['ind']+'.gz')
        data=path.read_bytes()
        assert sha256(data).hexdigest()==a['sha']
        rows+=json.loads(gzip.decompress(data))
        reports[d]=a
    assert len(rows)==len({(r['day'],r['k']) for r in rows})==4586
    assert all(r['day']<='2026-12-29' and (not r['settled'] or r['settled']>r['cut']) for r in rows)
    w.MINUTES=(8,7,5)
    w.choose_challengers=capture
    z=f.freeze(w.replay(sorted(rows,key=lambda r:r['cut'])),'ref')
    old=json.loads(Path('research/x20_refund_lanes_20261227.json').read_bytes())
    refunds={(r['day'],r['k']):r.get('refund','') for r in rows}
    for e in z:
        d,k=e['day'],e['k']
        e['refund']=refunds[d,k] if d in reports else old.get(d+'/'+k,'')
        assert not set(e['w'])&set(e['refund'])
    for d,a in reports.items():
        day=[e for e in z if e['day']==d]
        assert f.sums(day,f.WATCH)==a['watch_'+d]
        assert digest(sorted([[e['k'],e['minute'],e['source'],e['bucket'],*[e[m] for m in f.WATCH]] for e in day]))==a['predOnly_'+d]
    assert len(z)==2868
    return z
def audit(g):
    high=[e for e in g if e['pay']>=3000]
    misses=[e for e in high if not any(t[0]==e['w'][0] for t in e['K3'])]
    order=lambda e:min([t.index(e['w'][0])+1 for t in e['K3'] if e['w'][0] in t]+[4])
    return dict(n=len(g),high=len(high),leadMiss=len(misses),winnerAt=dict(Counter(order(e) for e in misses)),
        otherHead=sum(any(t[0]==e['w'][0] for m in ('ref','A','C','D','K') for t in e[m]) for e in misses),
        permutationCeiling=sum(any(sorted(t)==sorted(e['w']) for t in e['K3']) for e in high),
        K3hits=sum(e['w'] in e['K3'] for e in high),status=dict(Counter(e['flag'] for e in g)))
def compare(g):
    alert=[e for e in g if e['flag']=='alert']
    base=[settle(e,e['q']['paired']) for e in alert]
    out={}
    for m in methods:
        rows=[settle(e,e['q'][m]) for e in alert]
        assert all(r[2]==300 for r in rows)
        delta=[r[3]-t[3] for r,t in zip(rows,base)]
        day=Counter();venue=Counter()
        for r,y in zip(rows,delta):day[r[0]]+=y;venue[r[1]]+=y
        out[m]=dict(alert=metrics(rows),all=metrics([settle(e,e['q'][m]) for e in g]),
            changed=sum(e['q'][m]!=e['q']['paired'] for e in alert),
            gains=sum(r[4]>0 and not t[4] for r,t in zip(rows,base)),
            losses=sum(t[4]>0 and not r[4] for r,t in zip(rows,base)),
            delta=sum(delta),noBestRace=sum(delta)-max([0]+delta),
            noBestDay=sum(delta)-max([0]+list(day.values())),noBestVenue=sum(delta)-max([0]+list(venue.values())),
            highFirst=sum(e['pay']>=3000 and any(t[0]==e['w'][0] for t in e['q'][m]) for e in alert))
    return out
def run():
    z=replay()
    groups=dict(total=z,before28=[e for e in z if e['day']<'2026-12-28'],current=[e for e in z if e['source']==CURRENT],
        early=[e for e in z if e['day']<'2026-12-21'],late=[e for e in z if e['day']>='2026-12-21'],
        dec28=[e for e in z if e['day']=='2026-12-28'],dec29=[e for e in z if e['day']=='2026-12-29'])
    for name,g in groups.items():
        f.emit('diag_'+name,audit(g))
        f.emit('cmp_'+name,compare(g))
        f.emit('ex_'+name,{m:summary([settle(e,e['q'][m]) for e in g]) for m in exact})
    for d in sorted({e['day'] for e in z}):
        g=[e for e in z if e['day']==d]
        f.emit('trace_'+d,dict(hash=digest(sorted([[e['k'],e['minute'],e['flag'],e['q']] for e in g])),
             net={m:summary([settle(e,e['q'][m]) for e in g if e['flag']=='alert'])[5] for m in methods}))
    f.emit('independent_complete',True)
if __name__=='__main__':run()
