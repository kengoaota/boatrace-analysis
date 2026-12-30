"""Frozen X20 study, Dec 9-29 only. No portfolio uses race outcomes as input.
Recover archived trio settlement, verify published digests, evaluate equal cash.
"""
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
from itertools import groupby
import hashlib,json,gzip,sys
import numpy as np
import x20_podium_order as order
from x20_forward_audit_v1 import digest
from x20_replay_cash import refund_lanes,settle,basket,summary
from x20_rough_forward import CURRENT
from x20_podium_watch import plans
from x20_forward_loop import emit
from x20_skip_control import tail

FOLDER=Path('podium-fixed')
PRIOR=Path('research/results/x20_podium_20261230_order.json')
BEFORE='2026-12-28'
READ=lambda p:json.loads(p.read_bytes())
def batch(what,items):
    b=json.dumps(items,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
    (FOLDER/(what+'.gz')).write_bytes(gzip.compress(b,mtime=0,compresslevel=3))
    return hashlib.sha256(b).hexdigest()
def read(what):
    return json.loads(gzip.decompress((FOLDER/(what+'.gz')).read_bytes()))

# A set is scored as six possible orders. Avoid counting the other two bets twice.
def setkey(p):return ''.join(sorted(p))
def optimized(keep,prob,book):
    assert len(keep)==len(set(keep))==2
    seen=set(map(setkey,keep))
    group=Counter();free=Counter();market=Counter()
    for p in sorted(prob):
        k=setkey(p)
        group[k]+=float(prob[p])
        if p not in keep:
            free[k]+=float(prob[p])
            market[k]+=1/book[p]
    def top(s):return min(s,key=lambda k:(-s[k],k))
    return dict(top=top(group),free=top(free),market=top(market),
                disjoint=top({k:v for k,v in group.items() if k not in seen}))

def capture(previous,obs,kind,pred,e):
    previous(obs,kind,pred,e)
    if not e.get('ref'):return
    a=e['flag']=='alert'
    # The replay supplies only information available by the indicated timestamp.
    tickets={'K3':(e['K3'],[]),'ref':(e['ref'],[]),'protect':(e['protect'],[])}
    if a:
        book=obs['od3'];prob=pred[2];base=e['q']['paired']
        assert tail(book) is not None and min(book.values())>=15
        frozen=plans(base,e['protect'],book,prob)
        tickets.update(frozen)
        for m,(ts,trios) in frozen.items():
            assert len(ts)+len(trios)==3
        for key in ('paired','fit','cover','joint'):
            ts=e['q'][key]
            tickets[key]=(ts,[])
            for i in range(3):
                plan=(ts[:i]+ts[i+1:],[setkey(ts[i])])
                m=key+str(i)
                if m in tickets:assert tickets[m]==plan
                tickets[m]=plan
        for k,i in [('paired',0),('cover',1)]:
            keep=tickets[k+str(i)][0]
            for control,t in optimized(keep,prob,book).items():
                tickets[k+'_'+control]=(keep,[t])
        # Equal-cost negative control: choose a set with a deterministic pre-race draw.
        keep=tickets['cover1'][0]
        ordered=sorted(set(map(setkey,book)))
        h=int(hashlib.sha256(('x20blind/'+str(obs['decision'])+'/'+base[0]).encode()).hexdigest(),16)
        tickets['shuffle']=(keep,[ordered[h%len(ordered)]])
        assert all(len(x)+len(y)==3 for name,(x,y) in tickets.items() if name not in ('K3','protect','ref'))
        e['price']={p:book[p] for p in sorted(set(t for ts,_ in tickets.values() for t in ts))}
    e['locked']=tickets

def forecast():
    lab=order.lab
    old=lab.capture
    lab.make=order.choose;lab.methods=order.names
    lab.capture=lambda obs,kind,pred,e:capture(old,obs,kind,pred,e)
    z=lab.replay()
    prev=READ(PRIOR)
    hashes={};proposals=[]
    for d,g in groupby(z,key=lambda e:e['day']):
        group=list(g)
        hashes[d]=digest(sorted([[e['k'],e['minute'],e['flag'],e['q']] for e in group]))
        assert prev['slots_'+d]['hash']==hashes[d],d
        for e in group:
            assert e['minute'] in (8,5)
            p=dict(day=d,k=e['k'],v=e['v'],minute=e['minute'],decision=e['decision'],src=e['source'],
                price=e.get('price',{}),flag=e['flag'],t=e['locked'],kind=e['kind'],dual=bool(e['dual']),
                entry=e['entry'] if isinstance(e.get('entry'),bool) else bool(e.get('card')),ex=e['ex'],od2=e['od2'])
            proposals.append(p)
    assert len(hashes)==21
    return z,proposals,hashes

def verify_pay(z):
    from x20_forward_inputs import trio_cash
    from timing_deep_20261227 import cash
    from independent_five_exacta_20261226 import settled
    # All joined results are used solely in scoring, after ticket generation.
    pins=READ(PRIOR)['meta']['pinned']
    late={}
    for d,a in pins.items():
        b=(Path('forward-cache')/(d+'-'+a['live']+'-'+a['ind']+'.gz')).read_bytes()
        assert hashlib.sha256(b).hexdigest()==a['sha']
        for r in json.loads(gzip.decompress(b)):late[d,r['k']]=r
    counts=Counter();missing=[];pay=[];schedule={};n=Counter()
    for e in z:
        d,k=e['day'],e['k'];cut=e['decision']+60*e['minute'];w=e['w']
        n[d]+=1
        if d in pins:
            r=late[d,k]
            assert (r['cut'],r['w'],r['pay'],r['pay2'],r['refund'])==(cut,w,e['pay'],e['pay2'],e['refund'])
            prize=r.get('trio');counts['pinned']+=1
        else:
            root=Path('dec27' if d=='2026-12-27' else 'through26')/'live'/d
            if d not in schedule:
                schedule[d]=READ(root/'schedule.json')['races']
            sched=schedule[d][k]
            assert datetime.fromisoformat(d+'T'+sched['deadline_jst']+':00+09:00').timestamp()==cut
            file=root/'results'/(k+'.json')
            raw=READ(file)
            assert raw['status']=='confirmed' and datetime.fromisoformat(raw['fetched_at']).timestamp()>cut
            assert cash(raw)[0]=={w:e['pay']} and settled(file)=={tuple(map(int,w[:2])):e['pay2']},(d,k)
            assert set(refund_lanes(raw))==set(e['refund']),(d,k)
            prize=trio_cash(raw,w);counts['archived']+=1
        if prize is None:missing.append([d,k,e['flag']])
        elif prize==0:counts['void']+=1
        else:counts['confirmed']+=1
        if e['refund']:counts['withRefund']+=1
        pay.append(dict(day=d,k=k,w=w,pay=e['pay'],pay2=e['pay2'],refund=e['refund'],trio=prize,void3=prize==0))
    assert len(n)==21 and counts['archived']==2472 and counts['pinned']==396
    return pay,dict(counts=counts,missing=missing,dayCounts={d:[len(schedule[d]) if d in schedule else sum(x[0]==d for x in late),n[d]] for d in sorted(n)})

def stage():
    FOLDER.mkdir(exist_ok=True)
    z,p,hashes=forecast()
    psha=batch('tickets',p)
    pay,audit=verify_pay(z)
    ssha=batch('settlements',pay)
    info=dict(archived=hashes,prediction=psha,settlement=ssha,**audit)
    (FOLDER/'meta.json').write_text(json.dumps(info,sort_keys=True))
    emit('stage',info)

def records():
    info=READ(FOLDER/'meta.json')
    a,b=read('tickets'),read('settlements')
    assert len(a)==len(b)==2868 and info['prediction']==digest(a) and info['settlement']==digest(b)
    assert len({(x['day'],x['k']) for x in a})==len(a)
    z=[];excl=[]
    for p,e in zip(a,b):
        assert (p['day'],p['k'])==(e['day'],e['k'])
        if p['flag']=='alert' and e['trio'] is None:excl.append([p['day'],p['k']]);continue
        e=dict(p,**e);e['alert']=e['flag']=='alert'
        e['cash']={m:basket(e,x,y) for m,(x,y) in p['t'].items()}
        for m in ('K3','protect','ref'):
            assert e['cash'][m]==settle(e,e['t'][m][0])
        z.append(e)
    emit('excl',excl)
    return z

def cash(e,m):
    return e['cash'][m] if m in e['cash'] else e['cash']['protect']
def group(e,m):
    return e['t'][m] if m in e['t'] else e['t']['protect']
def describe(rows):
    s=summary(rows);paid=sorted((t[4] for t in rows),reverse=True)
    return s+[round((s[4]-sum(paid[:n]))*100/s[3],2) if s[3] else None for n in (1,5,10)]
def change(g,m,ref):
    pos=neg=added=dropped=both=0;diff=0
    for e in g:
        a,b=cash(e,m),cash(e,ref)
        pos+=int(a[4]>0 and b[4]==0);neg+=int(b[4]>0 and a[4]==0)
        added+=int(a[4]>0 and b[4]==0 and e['pay']>=3000)
        dropped+=int(b[4]>0 and a[4]==0 and e['pay']>=3000)
        both+=int(a[4]>0 and b[4]>0)
        diff+=a[3]-a[2]-b[3]+b[2]
    return [pos,neg,added,dropped,both,diff]
def interval(x):
    x=x[np.isfinite(x)]
    return np.percentile(x,[2.5,97.5]).round(2).tolist() if len(x) else []
def resample(z,methods,only_alert,ref,tag):
    rng=np.random.default_rng(20261230)
    report={}
    for field in ['day','v']:
        labs=sorted({e[field] for e in z});n=len(labs)
        x=rng.integers(n,size=(20000,n)) if field=='v' else ((rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3))%n).reshape(20000,-1)[:,:n]
        weights=np.column_stack([(x==i).sum(1) for i in range(n)])
        assert (weights.sum(axis=1)==n).all()
        sub=[[e for e in z if e[field]==t and (not only_alert or e['alert'])] for t in labs]
        def matrix(m):
            return np.array([[sum(cash(e,m)[i] for e in a) for i in [2,3]] for a in sub],dtype=np.int64)
        base=matrix(ref);delta={};r={}
        for m in methods:
            A=matrix(m)
            net=A[:,1]-A[:,0];dif=net-(base[:,1]-base[:,0])
            s,t=(weights@A).T
            delta[m]=weights@dif
            r[m]=dict(roi=interval(100*t[s>0]/s[s>0]),diff=interval(delta[m]),
             omitNet=int(net.sum()-net.max()),omitDelta=int(dif.sum()-dif.max()),
             worst= labs[int(np.argmin(net))],best=labs[int(np.argmax(net))],
             plus=int((net>0).sum()),gain=int((dif>0).sum()),loss=int((dif<0).sum()),groups=n)
        # Max absolute standardized bootstrap error across equal-cost arms.
        # Descriptive only, conditional on the observed days and selected family.
        st={m:np.std(d,ddof=1) for m,d in delta.items()}
        dev=[np.abs(d-d.mean())/st[m] for m,d in delta.items() if st[m]>0 and m not in ['K3','ref','protect']]
        if dev:
            critical=float(np.percentile(np.max(dev,axis=0),95))
            for m in methods:
                if m in ('K3','ref','protect'):continue
                own=matrix(m)-base;mean=int((own[:,1]-own[:,0]).sum())
                r[m]['simul95']=[round(mean+q*critical*st[m],2) for q in (-1,1)]
        report[field]=r
    emit('resample_'+tag,report)
def piece(e,m):
    ts,tr=group(e,m)
    assert len(ts)+len(tr)==3
    b=basket(e,[],tr) if tr else (0,)*6
    a=settle(e,ts)
    return [int(a[4]>0),int(b[4]>0),int(b[4]>0 and a[4]>0),int(b[4]>0 and a[4]==0),int(e['pay']>=3000 and a[4]>0),int(e['pay']>=3000 and b[4]>0),a[4],b[4],a[5]+b[5]]
def main():
    z=records()
    a=[e for e in z if e['alert']]
    methods=list(a[0]['cash']);current=[e for e in z if e['src']==CURRENT]
    main=['paired','cover1','fit0','paired0','paired1','cover','fitPrice','paired_top','paired_free','paired_market','paired_disjoint','cover_top','cover_free','cover_market','cover_disjoint','shuffle','K3','ref','protect']
    last=READ(PRIOR)
    for m in ('paired','fit0','cover1','paired0','paired1'):
        end='paired-1' if m=='paired' else m
        assert summary([cash(e,m) for e in z if e['day']>=BEFORE])==last['trio_both'][end]['whole'][:10]
    if len(a)==331:assert summary([cash(e,'paired') for e in a])==last['compare_total']['paired']['alert'][:10]
    for n,g in [('all',z),('before28',[e for e in z if e['day']<BEFORE]),('current',current),
                ('first',[e for e in z if e['day']<'2026-12-21']),('later',[e for e in z if e['day']>='2026-12-21']),
                ('strict',[e for e in z if e['dual']]),('saved',[e for e in z if e['kind']=='saved']),
                ('allInputs',[e for e in z if e['od2'] and e['entry'] and e['ex'] and e['flag']!='missing_odds']),
                ('noRefund',[e for e in z if not e['refund']]),('last2',[e for e in z if e['day']>=BEFORE])]:
        b=[e for e in g if e['alert']]
        emit('cost_'+n,{m:describe([cash(e,m) for e in g]) for m in main})
        emit('alert_'+n,{m:describe([cash(e,m) for e in b]) for m in methods})
        emit('changes_'+n,{m:change(b,m,'paired') for m in main})
        emit('components_'+n,{m:[sum(t) for t in zip(*(piece(e,m) for e in b))] for m in main if m not in ('ref','K3','protect')})
    for n,g in [('whole',z),('current',current)]:
        for alert in [False,True]:resample(g,main,alert,'paired',n+('_alerts' if alert else ''))
    brief=['paired','cover1','fit0','paired0','cover','paired_free','cover_free','ref','K3','protect']
    for f in ('day','v'):
        for key in sorted({e[f] for e in z}):
            g=[e for e in z if e[f]==key];h=[e for e in g if e['alert']]
            emit('by_'+f+'_'+key,dict(n=len(g),flag=len(h),high=sum(e['pay']>=3000 for e in h),
              scores={m:summary([cash(e,m) for e in h]) for m in brief}))
    emit('audit',dict(graded=len(z),days=len({e['day'] for e in z}),venues=len({e['v'] for e in z}),
      minute=dict(Counter(e['minute'] for e in z)),src=dict(Counter(e['src'] for e in z)),
      status=dict(Counter(e['flag'] for e in z)),current=len(current),high=sum(e['pay']>=3000 for e in a)))
    emit('complete',True)
if __name__=='__main__':
    if '--build' in sys.argv:stage()
    else:main()
