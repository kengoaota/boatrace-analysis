import x20_forward_loop as f
from x20_forward_loop import w,Path,json,gzip,hashlib,summary,settle,emit
from collections import Counter,defaultdict
from datetime import datetime
import itertools,math
from x20_switch import choices as previous,build as prior_build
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
    # Same maximum count. One optional exacta is reported separately.
    # No bet size changes after a miss and no access to race outcomes.
    fixed=sel['lean']
    strength=sum(q[x] for x in joint[:4])
    strong=union(fixed,joint[:1] if strength>=.30 else [])[:3]
    assert strong==sel['onestrong'][:3]
    def add(base,more):return union(base,more)[:3]
    out={name:sel[name] for name in ('lean','balanced','compact','k','onestrong')}
    out.update(strong=strong,hedge=add(fixed,joint[:2]),fill2=union(src,joint)[:2],fill3=union(src,joint)[:3])
    conditions={'always':True,'noK':not k,'low':sum(q[x] for x in fixed)<.10,
        'missing':not od,'book':bool(od),'thin':len(fixed)==1,'price':bool(od) and min(od.values())<=10,
        'stiff':strength>=.30,'open':strength<.30,'common':len(set(pool[:4])&set(fav[:4]))>=3}
    for name,ok in conditions.items():
        for tag,p in [('top',pool),('blend',joint),('market',fav)]:
            other=[x for x in p if x not in strong]
            out[tag+name]=add(strong,other[:1]) if ok else strong
            out[tag+'2'+name]=add(strong,p[:2]) if ok else strong
        # Mixed tickets: avoid a duplicate pair already covered by the triple.
        outside=[x for x in pairs if x not in [b[:2] for b in fixed]]
        for tag,sel2 in [('fav',pairs[0]),('outside',outside[0]),('protect',fixed[0][:2])]:
            out['E'+tag+name]=add(fixed,[sel2]) if ok else fixed
            out['S'+tag+name]=add(strong,[sel2]) if ok else strong
    for n in (.12,.15,.18,.21,.24):
        for label,order in [('prob',pool),('agree',joint)]:
            chosen=fixed[:]
            for pick in order:
                if len(chosen)>=3 or sum(q[x] for x in chosen)>=n:break
                if pick not in chosen:chosen.append(pick)
            out[label+str(n)]=chosen
    # Cap the total, never add on a losing streak. Test reallocating the
    # rare ticket slot, high-probability backup on missing K and shortlists.
    out={n:v for n,v in out.items() if n in ('lean','strong','k','topnoK','SoutsidenoK','onestrong','balanced')}
    for label,source in [('p',pool),('j',joint)]:
        other=next(x for x in source if x not in strong)
        for gate,allow in {
            'all':True,'three':q[other]>=.03,'five':q[other]>=.05,
            'top':other in pool[:2],'mutual':other in pool[:3] and other in fav[:3],
            'threeway':other in pool[:3] and (not od or q[other]*od[other]>=.75),
            'distinct':other[:2]!=strong[0][:2],
            'inner':other[0]=='1','near':q[other]>=.6*q[pool[0]],
            'weak':strength<.30,'quote':bool(od),
            'edge':not od or q[other]*od[other]>=.8,
            'fused':not od or q[other]*od[other]>=.6,
        }.items():
            more=[other] if allow and not k else []
            out[label+gate]=add(strong,more)
            out['two'+label+gate]=union(strong,more)[:2]
            out['trim'+label+gate]=union(head,more,joint[:1] if strength>=.30 else [],fixed)[:2]
            out['low'+label+gate]=union(k or pool[:1],joint[:1] if strength>=.30 else [],more,fixed if k else [])[:3]
    for n in (.04,.05,.06,.07):
        for label,source in [('r',pool),('j',joint)]:
            best=next(x for x in source if x not in fixed)
            out[label+str(n)]=add(fixed,[best] if q[best]>=n else [])
            out[label+'Cap'+str(n)]=union(head,[best] if q[best]>=n else [],fixed)[:2]
    return out

def paid(e,p):
    exact=[x for x in p if len(x)==2]
    a=settle(e,[x for x in p if len(x)==3])
    if not exact:return a
    b=settle(e,exact)
    return a[:2]+tuple(a[i]+b[i] for i in range(2,6))
def build(obs,kind,pred,e):
    # The baseline only sees archived as-of inputs. In the no-input
    # sensitivity, use the model's prior only, in a separate ledger.
    prior_build(obs,kind,pred,e)
    if not e.get('prod2'):
        pairs=w.order(pred[1])[:5]
        third=w.order({i:sum(a for p,a in pred[2].items() if p[-1]==i) for i in '123456'})[:2]
        e['fallback']=[pairs,third,[],pred[2],{},[]]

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
    missing=[]
    for key,e in out[5].items():
        if key not in lookup:
            e['args']=e['fallback'];missing.append(e)
    extended=sorted(z+missing,key=lambda e:(e['day'],e['decision'],e['k']))
    for e in extended:
        bets=options(e['args'])
        e['cash']={t:paid(e,b) for t,b in bets.items()}
        if e['day']=='2026-12-28':
            m=saved[e['k']]['methods']
            assert e['prod2']==m['X20']['p'] and e['marginal3']==m['third']['p'] and e['w']==saved[e['k']]['win']
            assert e.get('K3',[])==m.get('K3',{}).get('p',[])
    assert stats(z,'lean')[:6]==[4010,480,11.97,596900,669240,72340]
    names=list(z[0]['cash'])
    for label,a in [('early',[e for e in z if e['day']<='2026-12-20']),('late',[e for e in z if '2026-12-20'<e['day']<'2026-12-28']),('today',[e for e in z if e['day']=='2026-12-28']),('prior',[e for e in z if e['day']<'2026-12-28']),('all',z),('full',extended),('gap',missing),('K',[e for e in z if e.get('K3')]),('missingK',[e for e in z if not e.get('K3')])]:
        table={t:stats(a,t) for t in names}
        if label=='early':
            base=table['lean']
            usable=[t for t in names if table[t][6]>=100 and table[t][2]>base[2] and table[t][12]<=base[12] and table[t][10]<base[10] and table[t][5]>=.75*base[5]]
            emit('fitPick',[(min([t for t in usable if t.startswith(('E','S'))==mix],key=lambda t:(table[t][10],-table[t][7]),default='none')) for mix in (False,True)])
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
