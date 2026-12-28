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
    fav=sorted(pool,key=lambda x:od[x]) if od else pool
    consensus=sorted(pool,key=lambda t:pool.index(t)+fav.index(t))
    filtered=[x for x in tail if q[x]>=.015 and od[x]<100]
    sparse=[x for x in filtered if x[2] not in old]
    assert all(x not in core for x in filtered)
    lean=union(k or pool[:1],sparse)
    balanced=union(cross,consensus[:4],filtered)
    d.update(guard=core+filtered,lean=lean,balanced=balanced,bridge=union(cross or pool[:1],sparse))
    # Additions can only expand the same race's frozen tickets.
    # Vary conviction and independent book agreement without changing coverage.
    main=consensus[0]
    overlap=len(set(pool[:4])&set(fav[:4]))
    strength=sum(q[x] for x in consensus[:4])
    for label,gate in {
        'joint':bool(od) and overlap>=3,
        'strong':strength>=.30,
        'leader':q[main]>=.1,
        'compactPrice':bool(od) and min(od.values())<=10,
        'hit':bool(od) and main==fav[0]==pool[0],
        'double':bool(od) and q[main]>=.10 and overlap>=3,
        'wide':bool(od) and min(od.values())>10,
        'agree':bool(k) and bool(set(k)&set(consensus[:4])),
        'distinct':not set(k)&set(consensus[:4]),
        'noMarket':not od,
        'hasMarket':bool(od),
    }.items():
        d['go'+label]=balanced if gate else lean
        d['one'+label]=union(lean,[main]) if gate else lean
    for i,gate in enumerate((.7,.85,1,1.2)):
        extra=[x for x in consensus[:4] if od and q[x]*od[x]>=gate]
        d['edge'+str(i)]=union(lean,extra)
        d['plus'+str(i)]=union(lean,extra[:1])
    for i,n in enumerate((1,2,3)):
        d['cal'+str(i)]=union(lean,[x for x in pool[:n] if od and x in fav[:n]])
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
    # Day-level paired resampling. Exploratory ranges only, not post-selection guarantees.
    import numpy as np
    rng=np.random.default_rng(20261228)
    for label,a in [('pre',[e for e in z if e['day']<'2026-12-28']),('total',z)]:
        groups=defaultdict(list);venues=defaultdict(list)
        for e in a:
            groups[e['day']].append(e);venues[e['v']].append(e)
        idx=rng.integers(len(groups),size=(4000,len(groups)))
        base=np.array([score(g,'compact')[3:6] for g in groups.values()])
        for t in names:
            m=np.array([score(g,t)[3:6] for g in groups.values()])
            series=m[idx].sum(1);baseSeries=base[idx].sum(1)
            roi=100*series[:,1]/series[:,0];diff=roi-100*baseSeries[:,1]/baseSeries[:,0]
            band=lambda x:np.round(np.quantile(x,[.025,.975]),2).tolist()
            leave=[score([e for e in a if e['v']!=v],t)[6] for v in venues]
            gain=[int(m[i,2]) for i in range(len(m))]
            cash=0;top=0;dip=0;loss=0;streak=0
            for e in a:
                r=e['cash'][t];cash+=r[3]-r[2];top=max(top,cash);dip=max(dip,top-cash)
                loss=0 if r[4]>0 else loss+1;streak=max(streak,loss)
            emit('resample_'+label+'_'+t,dict(roi=band(roi),delta=band(diff),gain=band(series[:,2]-baseSeries[:,2]),worstDropVenue=min(leave),positiveDays=sum(x>0 for x in gain),positiveVenues=sum(score(g,t)[5]>0 for g in venues.values()),worstDay=min(gain),drawdown=dip,misses=streak))
    for h in (False,True):
        group=[e for e in z if bool(e.get('K3'))==h]
        emit('fallback_'+str(h),{t:score(group,t) for t in ('k','lean','balanced','compact')})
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
