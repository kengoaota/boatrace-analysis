"""Frozen independent pre-race scores; retrospective gate/selector comparisons only."""
from collections import defaultdict
from datetime import datetime,timedelta
from pathlib import Path
import json,math,hashlib,itertools
from x20_position_market import metrics

T=[''.join(t) for t in itertools.permutations('123456',3)]
TRAIN=('2026-12-09','2026-12-10','2026-12-11')
SPLIT='2026-12-14'
LIMIT='2026-12-12T00:00:00+09:00'
stamp=datetime.fromisoformat

def digest(x):
    return hashlib.sha256(x).hexdigest()

def features(lane,boats):
    b=boats.get(lane)
    course=b['course'] if b else int(lane)
    x=[float(course==i) for i in range(1,7)]
    if not b:return x+[0.]*6
    return x+[(b['national3']-5)/3,(b['local3']-5)/3,(b['motor3']-5)/3,
              (3.5-b['ex_rank'])/3,-b['st_bucket']/5,{'A1':1,'A2':.5,'B1':0,'B2':-.5}.get(b['grade'],0)]

def dot(w,x):
    return sum(a*b for a,b in zip(w,x))

def fit(rows):
    # Conditional multinomial logit for each successive finishing position.
    weights=[]
    vectors=[({l:features(l,r['boats']) for l in '123456'},r['actual']) for r in rows]
    for j in range(3):
        w=[0.]*12
        for _ in range(42):
            grad=[0.]*12
            for x,t in vectors:
                odds={l:math.exp(dot(w,z)) for l,z in x.items() if l not in t[:j]}
                total=sum(odds.values())
                for l,v in odds.items():
                    err=(l==t[j])-v/total
                    for k,f in enumerate(x[l]):grad[k]+=err*f
            w=[a+.9*(g/len(rows)-.025*a) for a,g in zip(w,grad)]
        weights.append(w)
    return weights

def normalize(x):
    total=sum(x)
    return [v/total for v in x]

def decide(w,boats,quotes):
    if len(quotes)!=120 or any(not math.isfinite(o) or o<=0 for o in quotes):raise ValueError('market')
    strengths=[{l:math.exp(dot(v,features(l,boats))) for l in '123456'} for v in w]
    field=[]
    for t in T:
        p=1.
        for j,l in enumerate(t):
            p*=strengths[j][l]/sum(v for k,v in strengths[j].items() if k not in t[:j])
        field.append(p)
    market=normalize([1/o for o in quotes])
    blended=normalize([p**.35*m**.65 for p,m in zip(field,market)])
    ids=[i for i,o in enumerate(quotes) if o>=100]
    if len(ids)<2:raise ValueError('pool')
    upset=sum(blended[i] for i in ids)
    outside=sum(p for t,p in zip(T,blended) if '1' not in t)
    # Tilt toward tickets whose model support exceeds normalized market support.
    value=[p*min(3,max(.33,f/m))**.5 for p,f,m in zip(blended,field,market)]
    def pick(v,pool=ids):
        return [T[i] for i in sorted(pool,key=lambda i:-v[i])[:2]]
    out_pool=[i for i in ids if '1' not in T[i]]
    picks=dict(field=pick(field),market=pick(market),blend=pick(blended),value=pick(value))
    picks['conditional']=pick(value,out_pool) if outside>=.20 and len(out_pool)>=2 else picks['value']
    return upset,outside,picks

def grade(row,prior,w,book):
    m=book['market'];cut=stamp(prior['cutoff']);limit=cut-timedelta(minutes=9)
    if not (book['prediction_sha256']==row['prediction_sha256'] and stamp(book['cutoff'])==cut
            and stamp(m['published_at'])<=stamp(m['odds_at'])<=limit and stamp(book['forecast_at'])<=limit
            and cut<=stamp(row['result_at']) and row['actual']==prior['actual']):
        raise ValueError('inconsistent pairing')
    upset,outside,picks=decide(w,row['boats'],m['quotes'])
    refunded=set(map(str,row['refunded']))
    scores={k:prior['scores'][k] for k in ('long_special','long_shadow')}
    for name,ts in picks.items():
        assert len(ts)==len(set(ts))==2
        scores[name]=[200,row['payout'] if row['actual'] in ts else 0,
                      100*sum(bool(set(t)&refunded) for t in ts),False]
    return dict(cutoff=prior['cutoff'],scores=scores,upset=upset,outside=outside,
                high=row['payout']>=10000,one_out='1' not in row['actual'],refund=bool(refunded))

def summarize(rows):
    rows=sorted(rows,key=lambda r:r['cutoff'])
    if not rows:return dict(n=0)
    result={}
    for k in rows[0]['scores']:
        d=metrics([r['scores'][k] for r in rows])
        d.pop('changed')
        d['actual_high_hits']=sum(r['high'] and r['scores'][k][1]>0 for r in rows)
        result[k]=d
    return dict(n=len(rows),high=sum(r['high'] for r in rows),one_out=sum(r['one_out'] for r in rows),
                refund_races=sum(r['refund'] for r in rows),metrics=result)

def compare(rows):
    out={}
    for name,selected in [('all',rows),('upset',[r for r in rows if r['upset']>=.20]),
                          ('outside',[r for r in rows if r['outside']>=.20]),
                          ('both',[r for r in rows if min(r['outside'],r['upset'])>=.20]),
                          ('below',[r for r in rows if r['upset']<.20])]:
        out[name]=summarize(selected)
    return out

def run(root,write):
    trainpaths=[root/d/'independent120_rank_source_v1.json' for d in TRAIN]
    if not all(p.exists() for p in trainpaths):return
    version=digest(Path(__file__).read_bytes())
    modelpath=root/'payout_gate_weights_v1.json'
    if modelpath.exists() and json.loads(modelpath.read_text()).get('version')==version:
        model=json.loads(modelpath.read_text())
    else:
        rows=[r for p in trainpaths for r in json.loads(p.read_text())['races']
              if not r['refunded'] and r['boats'] and stamp(r['result_at'])<stamp(LIMIT)]
        if not rows:return
        model=dict(version=version,train=TRAIN,n=len(rows),weights=fit(rows),
                   input_hash=[digest(p.read_bytes()) for p in trainpaths])
        write(modelpath,model)
    groups=defaultdict(list)
    for p in sorted(root.glob('20??-??-??/specialist_cache_v1.json')):
        folder=p.parent;day=folder.name
        if day<'2026-12-12':continue
        target=folder/'payout_gate_cache_v1.json'
        old=json.loads(target.read_text()) if target.exists() else {}
        if old.get('version')!=version:old={}
        signature=digest(p.read_bytes())
        if old.get('input')!=signature:
            prior=json.loads(p.read_text())['data']
            if not prior:continue
            rows={r['key']:r for r in json.loads((folder/'independent120_rank_source_v1.json').read_text())['races']}
            markets=json.loads((folder/'independent120_market_cache_v1.json').read_text())['races']
            data={}
            for k,r in prior.items():
                prev=old.get('data',{}).get(k,{})
                data[k]=prev if prev.get('source')==r['source'] else dict(
                    grade(rows[k],r,model['weights'],markets[k]),source=r['source'])
            old=dict(version=version,input=signature,data=data)
            write(target,old)
        for g in (day,'exploration' if day<SPLIT else 'holdout'):
            groups[g].extend(old['data'].values())
    report=dict(policy='payout-gate-v1',research_only=True,production_eligible=False,retrospective=True,
                version=version,train_dates=list(TRAIN),train_n=model['n'],threshold=.20,holdout_start=SPLIT,
                groups={g:compare(rows) for g,rows in groups.items()})
    target=root/'payout_gate_trial_v1.json'
    if not target.exists() or json.loads(target.read_text())!=report:write(target,report)

def selftest():
    q=[50.]*10+[120.]*110
    u,o,p=decide([[0.]*12]*3,{},q)
    assert 0<u<1 and 0<o<1 and all(len(set(ts))==2 and all(q[T.index(t)]>=100 for t in ts) for ts in p.values())
    assert o>=.20 and all('1' not in t for t in p['conditional'])
    assert summarize([])=={'n':0}
