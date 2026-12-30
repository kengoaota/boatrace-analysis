"""Additional frozen-data checks. No fresh fitting, daily replay, forecast or publisher changes."""
from collections import Counter,defaultdict
from pathlib import Path
from itertools import permutations
from hashlib import sha256
import gzip,json
import numpy as np
from x20_trio_history import records,read,READ,FOLDER,BEFORE,PRIOR,CURRENT,describe,resample,change,emit,digest,settle,basket,cash

TICKET='84588a5101ed7c3d7f2517cac618dac00075e657cf3b2ddfa12c52f419bf026e'
PAYOUT='812afdc3cf96a541440f05846b38d846bf68a6b083d9c22c7cefd495150df961'
PINS=READ(PRIOR)['meta']['pinned']
TRIPLES={''.join(p) for p in permutations('123456',3)}
PAIRS={p[:2] for p in TRIPLES}
MAIN=['paired','fit0','cover1','paired0','exact0','exact1','exact2','exactMarket','limitTrio','limitExact','sameSet','ref','K3','protect']
def inputs():
    rows={}
    for file in ('old.gz','last.gz'):
        data=Path(file).read_bytes()
        assert sha256(data).hexdigest()=={'old.gz':'ecf78a85fbf62e3e40b97253cf88f7fe0238c488f58c5859c1db82e3747f78a8','last.gz':'16750cc439fc60be585b8b04d2129396f209e993b49cc10ac5e442c492f43846'}[file]
        for r in json.loads(gzip.decompress(data)):
            rows[r['day'],r['k']]=r
    for day,info in PINS.items():
        p=Path('forward-cache')/(day+'-'+info['live']+'-'+info['ind']+'.gz')
        assert sha256(p.read_bytes()).hexdigest()==info['sha']
        for r in json.loads(gzip.decompress(p.read_bytes())):
            assert day==r['day']
            rows[day,r['k']]=r
    assert len(rows)==4586 and max(k[0] for k in rows)=='2026-12-29'
    return rows

def ready(r,t):
    obs=r['windows'][str(t)]
    assert obs['decision']==r['cut']-60*t
    return 'ready' if obs['pairs'] and obs['t'] else ('no_pair_or_third' if not obs['pairs'] and not obs['t'] else 'no_pair' if not obs['pairs'] else 'no_third')

def coverage(rows,keys,meta):
    counts=defaultdict(Counter)
    for k,r in rows.items():
        d=k[0]
        if d<'2026-12-09':continue
        c=counts[d];c['input']+=1
        if k in keys:c['T'+str(keys[k])]+=1
        else:
            reason=ready(r,5)
            c[reason if reason!='ready' else 'no_ref']+=1
    total=Counter()
    for d,(sched,eligible) in meta['dayCounts'].items():
        c=counts[d]
        c['scheduled']=sched;c['no_scored_input']=sched-c['input']
        assert c['no_scored_input']>=0 and c['T5']+c['T8']==eligible
        total+=c
    emit('population',dict(total=total,byDay=counts))
def tickets(p,o):
    # No settled fields here. The window and the precommitted ticket list suffice.
    q=p['t']['paired'][0]
    assert len(q)==3 and len(set(q))==3
    odds=o['od3']
    assert set(odds)==TRIPLES and min(odds.values())>=15 and all(p['price'][a]==odds[a] for a in q)
    top=Counter()
    for t in sorted(odds):top[t[:2]]+=1/odds[t]
    out={}
    for i in range(3):
        out['exact'+str(i)]=(q[:i]+q[i+1:],[],[q[i][:2]])
    m=min((x for x in top if x not in {a[:2] for a in q[1:]}),key=lambda t:(-top[t],t))
    out['exactMarket']=(q[1:],[],[m])
    same=sorted(q[0])==sorted(p['t']['fit'][0][0])
    cheap=odds[q[0]]<30
    full=(q,[],[])
    out['limitTrio']=(*p['t']['paired0'],[]) if cheap else full
    out['limitExact']=out['exact0'] if cheap else full
    out['sameSet']=(*p['t']['paired0'],[]) if same else full
    for a,b,c in out.values():assert len(a)+len(b)+len(c)==3 and all(x in PAIRS for x in c)
    return out

def markets(o):
    # Distinct books; no fallback, only observed valid quotes.
    result={'original':o['pairs']}
    for field,name,space in [('od2','two',PAIRS),('od3','three',TRIPLES)]:
        book=o.get(field)
        if not book or set(book)!=space or not all(v and v>0 for v in book.values()):continue
        p=Counter()
        for k in sorted(book):p[k[:2]]+=1/book[k]
        top=sorted(p,key=lambda x:(-p[x],x))
        for cnt in (8,10,12):result[name+str(cnt)]=top[:cnt]
    if 'two10' in result and 'three10' in result:
        # Average ranks across the two markets to reduce instability at the cutoff.
        ranks=Counter()
        for field in ('od2','od3'):
            p=Counter()
            for k in sorted(o[field]):p[k[:2]]+=1/o[field][k]
            for i,x in enumerate(sorted(p,key=lambda x:(-p[x],x))):ranks[x]+=i
        top=sorted(ranks,key=lambda x:(ranks[x],x))
        for cnt in (8,10,12):result['both'+str(cnt)]=top[:cnt]
    return result

def payout(e,t):
    a,b,c=t
    x=basket(e,a,b)
    if c:
        y=settle(e,c)
        x=x[:2]+tuple(x[i]+y[i] for i in range(2,6))
    assert x[2]==300 and x[5]<=300
    return x

def paired_effect(g,m):
    # Partition by outcome in the comparator and its replacement, solely for diagnosis.
    r=Counter()
    for e in g:
        x,y=cash(e,'paired'),cash(e,m)
        assert x[2]==y[2]==300
        tag='both' if x[4] and y[4] else 'new' if y[4] else 'lost' if x[4] else 'neither'
        r[tag]+=1;r[tag+'_cash']+=y[4]-x[4]
        r['refundDiff']+=y[5]-x[5]
        r['wins3000margin']+=int(y[4]>=3000)-int(x[4]>=3000)
        r['netDiff']+=y[3]-x[3]
    assert r['netDiff']==sum(v for k,v in r.items() if k.endswith('_cash'))+r['refundDiff']
    return r
def profile(g):
    a=[e for e in g if e['alert']]
    out={}
    for i in range(3):
        tri=[];pair=[];trio=[];flags=Counter()
        for e in a:
            p=e['t']['paired'][0][i]
            tri.append(settle(e,[p]));pair.append(settle(e,[p[:2]]));trio.append(basket(e,[],[p]))
            flags['first']+=int(p[0]==e['w'][0])
            flags['pair']+=int(p[:2]==e['w'][:2])
            flags['thirdOther']+=int(p[:2]==e['w'][:2] and p!=e['w'])
            flags['setOnly']+=int(sorted(p)==sorted(e['w']) and p!=e['w'])
        out[i]=dict(three=describe(tri),two=describe(pair),trio=describe(trio),stage=flags)
    return out
def exact_scores(g):
    m=sorted({k for e in g for k in e['exact']})
    both=[e for e in g if 'both10' in e['exact']]
    def table(group):
        x={k:describe([e['exact'][k] for e in group if k in e['exact']]) for k in m}
        return dict(results=x,passBoth=[k for k,v in x.items() if v[3] and v[1]*5>=4*v[0] and v[4]>=v[3]])
    return dict(available=table(g),common=table(both))
def classify(e):
    q=e['t']['paired'][0]
    return ['protected'+str(len(e['t']['protect'][0])),
            'samePrefix' if q[1][:2]==q[2][:2] else 'differentPrefix',
            'first<30' if e['price'][q[0]]<30 else 'first>=30',
            'overlap' if len({''.join(sorted(t)) for t in q})<3 else 'distinct']
def summarize(g):
    a=[e for e in g if e['alert']]
    return dict(n=len(g),alert=len(a),high=sum(e['pay']>=3000 for e in a),
        all={m:describe([cash(e,m) for e in g]) for m in MAIN},
        flagged={m:describe([cash(e,m) for e in a]) for m in MAIN},
        difference={m:change(a,m,'paired') for m in MAIN},
        source={m:paired_effect(a,m) for m in MAIN[1:-3]},slots=profile(a))

def fragility(g,m,ref):
    pos=[];neg=[];byD=Counter();byV=Counter();byDV=Counter()
    for e in g:
        a,b=cash(e,m),cash(e,ref)
        delta=a[3]-a[2]-b[3]+b[2]
        if delta>0:pos.append(delta)
        if delta<0:neg.append(delta)
        d,v=e['day'],e['v']
        byD[d]+=delta;byV[v]+=delta;byDV[d,v]+=delta
    pos.sort(reverse=True);total=sum(pos)+sum(neg)
    day=max(byD,key=byD.get);v=max(byV,key=byV.get)
    return dict(gain=len(pos),loss=len(neg),net=total,maxDay=day,maxVenue=v,
                afterBoth=total-byD[day]-byV[v]+byDV[day,v],
                zeroGains=[total-sum(pos[:i]) for i in (1,3,5,10)])
def run():
    meta=READ(FOLDER/'meta.json')
    assert meta['prediction']==TICKET and meta['settlement']==PAYOUT
    p=read('tickets')
    assert digest(p)==TICKET
    rows=inputs()
    forecasts={};checks=Counter()
    for item in p:
        k=item['day'],item['k'];minute=item['minute']
        r=rows[k];o=r['windows'][str(minute)]
        assert ready(r,minute)=='ready' and item['decision']==o['decision']
        if minute==5:checks['T5_after_'+ready(r,8)]+=1
        plans=tickets(item,o) if item['flag']=='alert' else {}
        forecasts[k]=dict(minute=minute,plans=plans,exact=markets(o))
    coverage(rows,{k:e['minute'] for k,e in forecasts.items()},meta)
    daily={}
    for d in sorted(meta['dayCounts']):
        daily[d]=digest([(k[1],forecasts[k]) for k in sorted(forecasts) if k[0]==d])
    emit('frozen',dict(daily=daily,check=checks,sourceTicket=TICKET,sourceSettlement=PAYOUT))
    # All proposed choices have now been fixed. Results are only joined below.
    z=records()
    assert len(z)==len(p)==2868
    for e in z:
        k=e['day'],e['k'];r=rows[k];proposed=forecasts[k]
        assert (r['w'],r['pay'],r['pay2'])==(e['w'],e['pay'],e['pay2'])
        e['exact']={m:settle(e,x) for m,x in proposed['exact'].items()}
        for m,t in proposed['plans'].items():e['cash'][m]=payout(e,t)
        if e['alert']:e['class']=classify(e)
    assert describe([cash(e,'paired') for e in z])==[2868,386,13.46,420300,598560,178260,142.41,126.85,21,4800,135.38,121.77,110.96]
    a=[e for e in z if e['alert']]
    assert len(a)==331
    current=[e for e in z if e['src']==CURRENT]
    groups={'all':z,'earlier':[e for e in z if e['day']<BEFORE],
        'last2':[e for e in z if e['day']>=BEFORE],'current':current,
        'dual':[e for e in z if e['dual']],'day29':[e for e in z if e['day']=='2026-12-29'],
        'earlyCurrent':[e for e in current if e['day']<BEFORE],
        'unknown':[e for e in z if e['src']=='unknown'],
        'T8':[e for e in z if e['minute']==8],
        'noRefund':[e for e in z if not e['refund']]}
    for tag,g in groups.items():
        ans=summarize(g)
        emit('detail_'+tag,ans)
        if tag in ['all','current','day29','dual','earlier','last2']:emit('two_'+tag,exact_scores(g))
        if tag in ['all','current','dual','earlier','last2']:
            for ref in ['paired','ref']:
                emit('stress_'+tag+'_'+ref,{m:fragility(g,m,ref) for m in MAIN})
    for c in sorted(set(v for e in a for v in e['class'])):
        group=[e for e in a if c in e['class']]
        ans=summarize(group)
        emit('subset_'+c,{k:ans[k] for k in ['alert','high','flagged','slots','difference']})
    for field in ('day','v'):
        for key in sorted({e[field] for e in z}):
            g=[e for e in z if e[field]==key]
            emit('full_'+field+'_'+key,{m:describe([cash(e,m) for e in g]) for m in MAIN})
    for tag,g in [('all',z),('current',current)]:
        for ref in ['paired','ref']:resample(g,MAIN,False,ref,tag+'_vs_'+ref)
    emit('complete',True)

if __name__=='__main__':run()
