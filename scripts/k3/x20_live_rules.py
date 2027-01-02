"""Live X20 mix and calibrated exactas. Only pre-cutoff inputs enter forecast().
p = trifectas (ordered triples) or stand-alone exactas, u = unordered trios,
e = exactas within a mixed basket. Each ticket costs 100 yen.
"""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json,math
import numpy as np
import rough_three
import x20_rank_live as rank31
import x20_forward_loop as loop
from x20_replay_cash import basket,settle
from x20_shadow_direction import clean,P2,P3

START='2026-12-30'
VERSION='x20-spread-mass-v1'
MIX='xSpread'
PAIR='mass80'
MIX_RULE='spreadOverlap-v1'
PAIR_RULE='pairCalibrated-v1'
RULES={MIX:MIX_RULE,PAIR:PAIR_RULE}
ALL_RULES={**RULES,rank31.KEY:rank31.RULE}
LABELS={rank31.KEY:'X20 高配当 3連単 A＋最大1点',MIX:'荒れ対応 3連単・3連複・2連単',PAIR:'2連単 累積予測80%'}
# Same 48 features, parameterization and tie order as x20_pair_probability.
S=sorted(P2)
CURRENT='third_place_marginal_fallback'
def design(o):
    en=o.get('entry') or {};ex=o.get('ex') or {}
    t=o.get('t') or [];x=o.get('pairs') or [];fixed,rejected=o.get('ax') or ([],[])
    b=clean(o.get('od2'),P2);c=clean(o.get('od3'),P3)
    c2=Counter()
    for p in sorted(c):c2[p[:2]]+=1/c[p]
    m={p:1/b[p] for p in S} if b else c2
    mu=sum(m.values())
    mean=sum(ex[p][0] for p in ex)/6 if ex else 0.
    def boat(i):
        win,local,rank,engine,boat=en[i] if en else [5,35,'B1',35,50]
        speed,course=ex[i] if ex else [mean,int(i)]
        return [(win-5)*.6,(local-35)/25,{'A1':1,'A2':.5,'B1':0,'B2':-.5}.get(rank,0),
                (engine-35)/15,(boat-50)/15,min(2,max(-2,(mean-speed)*10)),
                (int(i)-int(course))/2,float(i in fixed),float(i in rejected),float(i in t)]
    features=[]
    for p in S:
        i,j=p
        ref=[int(i==str(k)) for k in range(1,6)]
        second=[int(j==str(k)) for k in range(1,6)]
        reverse=p[::-1]
        hist=[p in x,p in x[:2],reverse in x,reverse in x[:2]]
        quote=math.log(m[p]/mu) if m else 0.
        market3=math.log(c2[p]/sum(c2.values())) if c2 else 0.
        spread=market3-quote if c2 and b else 0.
        row=ref+second+boat(i)+boat(j)+[int(j)-int(i)==1,int(i)-int(j)==1,abs(int(i)-int(j))/4]+hist
        row+=[int(v and o['mode']==CURRENT) for v in hist]+[int(not m)*v for v in ref]+[spread,quote]
        features.append(row)
    z=np.asarray(features,dtype=float);z-=z.mean(axis=0)
    assert np.isfinite(z).all()
    return z,{p:m[p]/mu for p in S} if m else {},'two' if b else 'three' if c else 'neither'
def distribution(x,w):
    v=x@w
    q=np.exp(v-v.max());q=q/q.sum()
    return dict(zip(S,q.tolist()))

def model_id(model):
    return sha256(json.dumps(model,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def read_model(path,day):
    model=json.loads(path.read_bytes())
    assert model['schema']==VERSION and START<=model['day']<=day
    assert len(model['pair'])==48 and [len(v) for v in model['weights']]==[19]*3
    assert np.isfinite(model['pair']).all() and np.isfinite(model['weights']).all()
    assert len(model['train'])==2 and min(model['train'])>0
    return model

def load_daily(root,day,existing=None):
    # Pin the version for the entire publication day including runner restarts.
    chosen=existing or day
    assert START<=chosen<=day
    folder=root/'calibration'/'weights'
    prior=sorted(p for p in folder.glob('????-??-??.json') if START<p.stem<=chosen)
    path=prior[-1] if prior else Path(__file__).with_name('spread-seed.json')
    data=read_model(path,chosen)
    assert not existing or data['day']==existing
    return data

def exacta(obs,model):
    if not obs.get('pairs'):return None
    x,_,book=design(obs)
    prob=distribution(x,np.asarray(model['pair']))
    picks=[];mass=0.
    for p in sorted(S,key=lambda t:(-prob[t],t)):
        picks.append(p);mass+=prob[p]
        if mass>=.80:break
    assert mass>=.8 and len(picks)==len(set(picks))
    return dict(p=picks,u=[],rule=PAIR_RULE,book=book,mass=round(mass,8))

def mix(base,prices,prob):
    q=base['p'][:]
    unordered=[];exact=[];overlap=False;long=False
    if base['mode']=='alert':
        assert len(q)==3 and len(set(q))==3
        long=prices[q[0]]>=30
        overlap=len({''.join(sorted(t)) for t in q})<3
        if long or overlap:
            first=q[0]
            if base['baseN']==1:
                first=min((p for p in prices if p not in q[1:]),
                          key=lambda p:(-prob[p],prices[p],p))
            unordered=[''.join(sorted(first))]
            q=q[1:]
        second=q[-2]
        rest=q[:-2]+q[-1:]
        if (any(p[:2]==second[:2] for p in rest)
            or any(sorted(p)==sorted(second) for p in rest+unordered)):
            exact=[second[:2]]
            q=rest
        assert q[-1]==base['p'][-1] and len(q)+len(unordered)+len(exact)==3
    return dict(rule=MIX_RULE,mode=base['mode'],min15=base['min15'],p=q,u=unordered,e=exact,
                gateLong=long,gateOverlap=overlap,points=len(q)+len(unordered)+len(exact))

def forecast(o,kind,v,counts,model,need):
    """No access to the race result, settlement, or closing odds."""
    out={}
    if not o.get('pairs'):return out
    if PAIR in need:out[PAIR]=exacta(o,model)
    if (MIX in need or rank31.KEY in need) and o.get('t'):
        venue=[Counter(x) for x in model['venue'].get(v,[{}, {}, {}])]
        X,C=loop.w.make_features(o,venue)
        fit=loop.w.distribution(X,C,[np.asarray(t) for t in model['weights']])
        d=loop.w.choose(o,kind,fit,counts)
        loop.candidates(o,kind,fit,d)
        if d.get('ref') and rank31.KEY in need:
            out[rank31.KEY]=rank31.proposal(d['A'],fit[2],o.get('od3'))
        if d.get('ref') and MIX in need:
            base=rough_three.select(d['K3'],d['ref'],d['bucket']=='early',o['pairs'],o['t'],o['od3'],fit[2])
            if base:out[MIX]=mix(base,o['od3'],fit[2])
    return out

def freeze(row,minute,proposals,now,identifier):
    if row.get('done') or minute not in (8,5) or row.get('release')!=VERSION:return
    if not row['cut']-minute*60<=now<row['cut']-120:return
    for k,p in proposals.items():
        if k not in ALL_RULES or not p or p['rule']!=ALL_RULES[k]:continue
        if k==rank31.KEY and row.get('rankRelease')!=rank31.RULE:continue
        row['methods'].setdefault(k,dict(p,at=int(now),m=minute,live=True,model=identifier))

def grade(r,k,z):
    if 'result' in z or not z.get('live') or not r.get('w'):return
    if k==rank31.KEY:
        rank31.grade(r,z)
        return
    if k==PAIR:
        if r.get('pay2') is None:return
        a=settle(r,z['p'])
    else:
        if r.get('pay') is None or (z['u'] and r.get('trio') is None):return
        if z['e'] and r.get('pay2') is None:return
        a=basket(dict(r,void3=r.get('trio')==0),z['p'],z['u'])
        if z['e']:
            b=settle(r,z['e'])
            a=a[:2]+tuple(a[j]+b[j] for j in range(2,6))
        z['high']=r['pay']>=3000
        assert a[2]==100*z['points']
    z['result']=[int(a[4]>0),a[2],a[3]]
    z['refund']=a[5]

def metrics(items):
    graded=[t for t in items if 'result' in t]
    n=len(graded)
    hits,cost,gross=[sum(t['result'][i] for t in graded) for i in range(3)]
    return dict(saved=len(items),graded=n,pending=len(items)-n,hits=hits,stake=cost,
                paid=gross,refund=sum(t['refund'] for t in graded),net=gross-cost,
                hitPct=round(100*hits/n,2) if n else None,roi=round(100*gross/cost,2) if cost else None)

def summarize(data,model):
    primary=dict(version=VERSION,model=model_id(model),modelDay=model['day'],trained=model['train'],
                 stakePerTicket=100,mixed=MIX,exacta=PAIR,labels=LABELS,methods={})
    rules=ALL_RULES if data['day']>=rank31.START else RULES
    for name,rule in rules.items():
        batch=[]
        for k,r in data['races'].items():
            z=r['methods'].get(name)
            if (z and z.get('rule')==rule and z.get('live') and z.get('model')==primary['model']
                and z['m'] in (8,5) and r['cut']-60*z['m']<=z['at']<r['cut']-120):
                batch.append((k[:2],z))
        extra={}
        if name==rank31.KEY:
            extra=rank31.breakdown([z for _,z in batch],metrics)
            batch=[(v,z) for v,z in batch if not z.get('cancelled')]
        section=dict(rule=rule,**extra,all=metrics([z for v,z in batch]),
           venues={v:metrics([z for w,z in batch if w==v]) for v in sorted({w for w,z in batch})})
        if name==MIX:
            section['alert']=metrics([z for v,z in batch if z['mode']=='alert'])
            section['exchanged']=metrics([z for v,z in batch if z['e']])
        primary['methods'][name]=section
    data['primary']=primary
    return primary
