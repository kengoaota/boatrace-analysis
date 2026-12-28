import x20_forward_loop as f
from x20_forward_loop import w,Path,json,gzip,hashlib,summary,settle,emit
from collections import Counter,defaultdict
from datetime import datetime
import itertools,math
from x20_switch import choices as previous,build
from x20_replay_cash import basket
def options(arg):
    pairs,third,k,q,od,old=arg
    sel=previous(*arg)
    src=sel['lean']
    def union(*xs):return list(dict.fromkeys(t for x in xs for t in x))
    pool=sorted([ab+c for ab in pairs for c in '123456' if c not in ab],key=lambda x:(-q[x],x))
    fav=sorted(pool,key=lambda x:od[x]) if od else pool
    joint=sorted(pool,key=lambda t:pool.index(t)+fav.index(t))
    swap=[x[0]+x[2]+x[1] for x in k if x[1] in third]
    head=k or pool[:1]
    out={n:sel[n] for n in ['lean','balanced','compact','k','bridge','both','plus3','onestrong','onejoint','onecompactPrice']}
    out.update(main=union(src,pool[:1])[:3],joint=union(src,joint[:1])[:3],
        mandatory=union(head,joint[:1],src)[:3],
        hedge=union(src,joint[:2])[:3],wide=union(head,pool[:2])[:3],
        fill2=union(src,joint)[:2],fill3=union(src,joint)[:3],
        cover=union(src,swap,joint[:1])[:3],
        oneMore=union(src,[next(x for x in joint if x not in src)])[:3])
    for label,a in [('p',pool),('j',joint),('m',fav)]:
        for i in (1,2):
            add=a[:i]
            for gate,use in {
                'noK':not k,'k':bool(k),'noBook':not od,'book':bool(od),
                'weak':sum(q[x] for x in src)<.1,'differ':a[0] not in src,
                'short':len(src)==1,'thin':len(src)==1 and not k,
                'high':q[a[0]]>=.10,'conf':sum(q[x] for x in a[:3])>=.25,
                'joint':bool(od) and fav[0]==pool[0],
                'same':bool(od) and a[0] in fav[:3] and a[0] in pool[:3],
                'odds':bool(od) and min(od.values())<=10,
                'model':not od or q[a[0]]*od[a[0]]>=.8,
                'first':a[0][0]=='1',
            }.items():
                out[label+str(i)+gate]=union(src,add)[:3] if use else src
    return out

def stats(g,t):
    import statistics
    records=[e['cash'][t] for e in g]
    a=summary(records)
    assert a[0]==len(g)
    net=peak=dip=miss=streak=loss=losing=start=0;days=Counter();vs=Counter()
    for i,r in enumerate(records):
        gain=r[3]-r[2];net+=gain;peak=max(peak,net);dip=max(dip,peak-net)
        days[r[0]]+=gain;vs[r[1]]+=gain
        miss=0 if r[4]>0 else miss+1
        if miss>streak:start=i-miss+1;streak=miss
        loss=0 if gain>=0 else loss+1;losing=max(losing,loss)
    if t=='lean' and len(g)==4010:
        z=g[start:start+streak]
        emit('worst',[z[0]['day'],z[0]['k'],z[-1]['day'],z[-1]['k'],dict(Counter(e['v'] for e in z)),sum(bool(e.get('K3')) for e in z),sum(e['od3'] for e in z),sum(e['cash'][t][2]-e['cash'][t][3] for e in z)])
    return a+[streak,losing,dip,sum(x>0 for x in days.values()),min(days.values()),sum(x>0 for x in vs.values()),sum(r[4]>=3000 for r in records)]
def check(out,rows):
    z=f.freeze(out,'args')
    lookup={(e['day'],e['k']) for e in z}
    gap=[r for r in rows if (r['day'],r['k']) not in lookup]
    emit('gaps',[len(gap),dict(Counter(r['day'] for r in gap)),{m:{k:sum(bool(r['windows'][m][k]) for r in gap) for k in ('pairs','t','entry','ex','od2','od3','ax')} for m in ('10','8','7','5','2')}])
    saved=json.loads(Path('ledger/2026-12-28/x20.json').read_text())['races']
    for e in z:
        bets=options(e['args'])
        e['cash']={t:settle(e,b) for t,b in bets.items()}
        if e['day']=='2026-12-28':
            m=saved[e['k']]['methods']
            assert e['prod2']==m['X20']['p'] and e['marginal3']==m['third']['p'] and e['w']==saved[e['k']]['win']
            assert e.get('K3',[])==m.get('K3',{}).get('p',[])
    assert stats(z,'lean')[:6]==[4010,480,11.97,596900,669240,72340]
    names=list(z[0]['cash'])
    for label,a in [('early',[e for e in z if e['day']<='2026-12-20']),('late',[e for e in z if '2026-12-20'<e['day']<'2026-12-28']),('today',[e for e in z if e['day']=='2026-12-28']),('prior',[e for e in z if e['day']<'2026-12-28']),('all',z),('K',[e for e in z if e.get('K3')]),('missingK',[e for e in z if not e.get('K3')])]:
        table={t:stats(a,t) for t in names}
        if label=='early':
            base=table['lean']
            usable=[t for t in names if table[t][6]>=100 and table[t][2]>base[2] and table[t][12]<=base[12]*1.2 and table[t][10]<base[10]]
            emit('fitPick',min(usable,key=lambda t:(table[t][10],-table[t][7])) if usable else 'no pass')
        for i in range(0,len(names),25):emit('scores_'+label+'_'+str(i),{t:table[t] for t in names[i:i+25]})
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
    check(out,rows)
if __name__=='__main__':main()
