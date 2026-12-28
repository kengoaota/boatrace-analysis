import x20_forward_loop as f
from x20_forward_loop import w,Path,json,gzip,hashlib,summary,settle,emit
from collections import Counter

def build(obs,kind,pred,e):
    f.candidates(obs,kind,pred,e)
    if not e.get('prod2'):return
    ps=e['prod2'];third=e['marginal3'];q=pred[2];prices=obs['od3'] or {}
    flat=[p+i for p in ps for i in third if i not in p]
    ranks=sorted([p+i for p in ps for i in '123456' if i not in p],key=lambda x:(-q[x],x))
    cond=e['alt']['cond']
    k=e.get('K3',[])
    def join(*a):return list(dict.fromkeys(x for g in a for x in g))
    cross=join(k,[x[0]+x[2]+x[1] for x in k if x[1] in third])
    d={'base':flat,'ten':e['alt']['vSame'],'oneEach':cond[::2],'K':k or ranks[:1],'xK':cross or ranks[:1]}
    for n in (1,2,3,4,5,6,7):
        d['top'+str(n)]=ranks[:n]
        d['core'+str(n)]=join(k,ranks[:n])
        d['swap'+str(n)]=join(cross,ranks[:n])
        d['limit'+str(n)]=join(k,ranks)[:n]
        d['keep'+str(n)]=join(k,sorted(flat,key=lambda x:-q[x])[:n])
    for n in (2,3,4,5):
        for power in (.25,.5,.75):
            ranked=sorted(ranks,key=lambda x:-q[x]*prices.get(x,1)**power)
            d['value'+str(power)+'_'+str(n)]=join(k,ranks[:1],ranked)[:n]
    for i in range(5):d['slot'+str(i)]=[x for x in flat if x[:2]==ps[i]]
    # Retain the best short list. Compare substituting or adding one longer-priced outcome.
    for n in (3,4,5):
        for threshold in (20,30,50):
            for mode in ('prob','edge','gap'):
                core=join(cross,ranks[:n])
                pool=[x for x in ranks if x not in core and prices.get(x,0)>=threshold]
                if mode=='gap':pool=[x for x in pool if x[2] not in third]
                if mode=='edge':pool.sort(key=lambda x:-q[x]*prices[x]**.5)
                d[mode+str(n)+'_'+str(threshold)]=core+pool[:1]
    e['test']=d

def check(out):
    z=f.freeze(out,'test')
    saved=json.loads(Path('ledger/2026-12-28/x20.json').read_text())['races']
    today=[e for e in z if e['day']=='2026-12-28']
    assert len(today)==len(saved)
    for e in today:
        m=saved[e['k']]['methods']
        assert e['prod2']==m['X20']['p'] and e['marginal3']==m['third']['p'] and e['w']==saved[e['k']]['win']
        assert e.get('K3',[])==m.get('K3',{}).get('p',[])
    def table(a):
        return {name:summary([settle(e,e['test'][name]) for e in a if e['test'][name]]) for name in z[0]['test']}
    early=table([e for e in z if e['day']<='2026-12-20'])
    best=max((t for t in early if early[t][0]==early['base'][0] and early[t][2]>=early['base'][2]),key=lambda t:early[t][7])
    emit('bestfit',best)
    emit('bestLong',max((t for t in early if t.startswith(('edge','gap','prob')) and early[t][2]>=early['base'][2]),key=lambda t:early[t][7]))
    for name,a in [('early',[e for e in z if e['day']<='2026-12-20']),('late',[e for e in z if '2026-12-20'<e['day']<'2026-12-28']),('today',today),('live',[e for e in today if saved[e['k']]['methods']['third']['live']]),('prior',[e for e in z if e['day']<'2026-12-28'])]:
        emit('summary_'+name,table(a))
        emit('high_'+name,dict(Counter(t for e in a if e['pay']>=3000 for t,p in e['test'].items() if e['w'] in p)))
        emit('coverage_'+name,[len(a),sum(bool(e.get('K3')) for e in a)])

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
