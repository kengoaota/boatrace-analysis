import x20_forward_loop as f
from x20_forward_loop import w,Path,json,gzip,hashlib,summary,settle,emit
from collections import Counter,defaultdict
from datetime import datetime
import itertools,math
def choices(pairs,third,k,q,od,old):
    def union(*xs):return list(dict.fromkeys(t for x in xs for t in x))
    pool=sorted([ab+c for ab in pairs for c in '123456' if c not in ab],key=lambda x:(-q[x],x))
    swaps=[x[0]+x[2]+x[1] for x in k if x[1] in third]
    cross=union(k,swaps)
    core=union(cross,pool[:4])
    reserve=[x for x in pool if x not in core and od.get(x,0)>=50 and x[2] not in third]
    tail=reserve[:1]
    d={'compact':core+tail,'core':core,'k':k or pool[:1],'both':cross or pool[:1],
       'standard':[ab+c for ab in pairs for c in third if c not in ab],
       'first2':union(k,pool[:2]),'first3':union(k,pool[:3]),'first4':union(k,pool[:4]),
       'small':union(cross,pool[:2]),'middle':union(cross,pool[:3])}
    # Re-rank leading positions by agreement with the book, then admit
    # the same pre-race longshot at most once. Do not replace missing prices.
    fav=sorted(pool,key=lambda x:od[x]) if od else pool
    consensus=sorted(pool,key=lambda t:pool.index(t)+fav.index(t))
    weighted=sorted(pool,key=lambda x:-q[x]*od.get(x,1)**.25)
    filtered=[x for x in tail if q[x]>=.015 and od[x]<100]
    sparse=[x for x in filtered if x[2] not in old]
    d['guard']=core+filtered
    d['prior']=core+sparse
    d['skipDup']=union(k,pool[:4],filtered)
    d['valueSwaps']=union(k,[x for x in swaps if od.get(x,0)*q[x]>=.8],pool[:4],filtered)
    for label,anchor in [('c',cross),('k',k)]:
        for n in (3,4,5):
            cap=label+str(n)
            d['price'+cap]=union(union(anchor,pool[:1],weighted)[:n],filtered)
            d['merge'+cap]=union(anchor,consensus[:n],filtered)
            d['match'+cap]=union(anchor,pool[:1],[x for x in pool[:n] if x in fav[:n]],filtered)
            d['min'+cap]=union(anchor,pool[:1],[x for x in pool[1:n] if not od or od[x]*q[x]>=.7],filtered)
            d['protect'+cap]=union(anchor,pool[:n],filtered)
            d['lead'+cap]=union(anchor,pool[:1],weighted[:n],filtered)
    # No extra exposure when model and odds differ strongly on low-probability tickets.
    for label,head in [('defend',k),('cover',cross)]:
        d[label]=union(head or pool[:1],filtered)
        d[label+'2']=union(head or pool[:2],sparse)
        d[label+'new']=union(head or pool[:2],filtered if old else [])
        d[label+'backup']=union(head or pool[:4],filtered)
        d[label+'rare']=union(head or pool[:1],sparse)
        d[label+'gate']=union(head or pool[:1],filtered if k and len(k)==1 else [])
        d[label+'pair']=union(head or pool[:1],[x for x in filtered if x[:2] not in [p[:2] for p in head]])
    # Change breadth by the probability of the marginal ticket.
    for n in (3,4,5):
        for j,lower in enumerate((.03,.04,.05)):
            d['conf%d%d'%(n,j)]=union(cross,pool[:1],[x for x in pool[1:n] if q[x]>=lower],filtered)
    return d

def build(obs,kind,pred,e):
    f.candidates(obs,kind,pred,e)
    if not e.get('prod2'):return
    e['args']=[e['prod2'],e['marginal3'],e.get('K3',[]),pred[2],obs['od3'] or {},obs['t'] or []]
    e['when']=obs['decision']

def score(g,t):
    a=summary([e['cash'][t] for e in g])
    assert a[0]==len(g)
    return a+[sum(e['cash'][t][4]>=3000 for e in g)]
def choose_day(g,names,ref):
    if len(g)<300:return {t:'compact' for t in ('walk','steady','profit')}
    stats={t:score(g,t) for t in names}
    # Cash / hit constraints fixed before examining the later days.
    def pick(keep,field):
        return max([t for t in names if keep(stats[t])] or [ref],key=lambda t:stats[t][field])
    base=stats[ref]
    return dict(walk=pick(lambda x:x[2]>=base[2],7),steady=pick(lambda x:x[2]>=base[2]-3,7),profit=pick(lambda x:x[2]>=base[2]-.5 and x[3]<=base[3],5))

def check(out):
    z=f.freeze(out,'args')
    saved=json.loads(Path('ledger/2026-12-28/x20.json').read_text())['races']
    names=None
    for e in z:
        opts=choices(*e['args'])
        assert all(opts.values()) and (not names or list(opts)==names)
        names=list(opts)
        e['cash']={t:settle(e,picks) for t,picks in opts.items()}
    previous=[];picks={}
    for day,g in itertools.groupby(z,key=lambda e:e['day']):
        a=list(g)
        dt=datetime.fromisoformat(day+'T00:00:00+09:00').timestamp()
        seen=[e for e in previous if e['settled'] and e['settled']<=dt]
        assert all(e['day']<day for e in seen)
        picked=choose_day(seen,names,'compact')
        picks[day]=list(picked.values())
        for e in a:
            for key,rule in picked.items():e['cash'][key]=e['cash'][rule]
        previous.extend(a)
    emit('picks',picks)
    names+=['walk','steady','profit']
    today=[e for e in z if e['day']=='2026-12-28']
    for e in today:
        m=saved[e['k']]['methods']
        assert e['prod2']==m['X20']['p'] and e['marginal3']==m['third']['p'] and e['w']==saved[e['k']]['win']
        assert e.get('K3',[])==m.get('K3',{}).get('p',[])
    assert len(today)==180 and score(today,'compact')[:6]==[180,66,36.67,98700,106650,7950]
    for name,a in [('early',[e for e in z if e['day']<='2026-12-20']),('late',[e for e in z if '2026-12-20'<e['day']<'2026-12-28']),('today',today),('live',[e for e in today if saved[e['k']]['methods']['third']['live']]),('prior',[e for e in z if e['day']<'2026-12-28']),('known',[e for e in z if e['day']<'2026-12-28' and e.get('K3')]),('modern',[e for e in z if e['day']<'2026-12-28' and e.get('K3') and e['mode']!='unknown']),('all',z)]:
        emit('metrics_'+name,{t:score(a,t) for t in names} if a else {})
    daily={t:{d:score(list(r),t)[:8] for d,r in itertools.groupby(z,key=lambda e:e['day'])} for t in names}
    for t,stats in daily.items():emit('byday_'+t,stats)
    for t in names:
        if not t.startswith(('guard','protect','min','merge','defend','cover','compact','walk','price','match','prior','valueSwaps','skipDup')):continue
        a=[e for e in z if e['day']<'2026-12-28']
        groups=defaultdict(list)
        for e in a:groups[e['v']].append(e)
        emit('venue_'+t,{v:score(g,t)[:8] for v,g in groups.items()})
    emit('complete',True)
def main():
    LIMIT=f.LIMIT
    assert w.checks() and f.check_cash()
    rows=w.get_rows()
    manifest=json.loads(Path('forward-manifest.json').read_text())
    for day,x in sorted(manifest.items()):
        b=Path(x['path']).read_bytes()
        assert hashlib.sha256(b).hexdigest()==x['sha']
        extra=json.loads(gzip.decompress(b))
        assert all(e['day']==day>LIMIT and (not e['settled'] or e['settled']>e['cut']) for e in extra)
        rows.extend(extra)
    assert len(rows)==len(set((e['day'],e['k']) for e in rows))
    w.choose_challengers=build
    w.MINUTES=(8,7,5)
    out=w.replay(sorted(rows,key=lambda e:e['cut']))
    # Join refund lanes only after all odds snapshots have produced decisions.
    # Earlier inputs stay byte-identical to the original benchmarks.
    lanes=json.loads((Path(__file__).parent/'x20_refund_lanes_20261227.json').read_text())
    for r in rows:
        refund=lanes.get(r['day']+'/'+r['k'],'') if r['day']<=LIMIT else r.get('refund','')
        assert not set(refund).intersection(r['w'])
        for m in w.MINUTES:
            e=out[m][r['day'],r['k']]
            e.update(refund=refund,trio=r.get('trio'),void3=r.get('trio')==0)
    check(out)
if __name__=='__main__':main()
