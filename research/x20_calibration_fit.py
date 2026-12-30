"""Daily fit for the two X20 additions. Only historical examples enter the data blocks."""
from collections import Counter,defaultdict
from datetime import datetime
from itertools import groupby
from pathlib import Path
import hashlib, json
import numpy as np
from podium_models_20261227 import PREFIX,posterior,make_features
from x20_pair_probability import S,design

def start(day):
    return datetime.fromisoformat(day+'T00:00:00+09:00').timestamp()

def venue_before(parts,day):
    history=defaultdict(lambda:[Counter(),Counter(),Counter()])
    cutoff=start(day)
    for a in parts:
        for v,y in zip(a['v'][a['visible']<=cutoff],a['win'][a['visible']<=cutoff]):
            for i,k in enumerate(y):history[str(v)][i][str(k)]+=1
    return history

def block(parts,rows):
    d=rows[0]['day']
    assert all(r['day']==d for r in rows)
    venue=venue_before(parts,d)
    a=defaultdict(list)
    for r in sorted(rows,key=lambda r:r['cut']):
        if not r['settled']:continue
        assert r['settled']>r['cut'] and len(set(r['w']))==3
        obs=r['windows']['7']
        assert obs['decision']==r['cut']-420
        X,C=make_features(obs,venue[r['v']])
        for j in range(3):
            ix=PREFIX[j].index(r['w'][:j])
            a['x'+str(j)].append(X[j][ix])
            a['y'+str(j)].append(C[j][ix].index(r['w'][j]))
        a['v'].append(r['v']);a['win'].append(r['w']);a['visible'].append(r['settled'])
    for r in sorted(rows,key=lambda r:r['k']):
        if not r['settled']:continue
        for minute in (8,5):
            o=r['windows'][str(minute)]
            if o['pairs']:
                assert o['decision']==r['cut']-minute*60
                a['xp'].append(design(o)[0])
                a['yp'].append(S.index(r['w'][:2]))
                a['pairTime'].append(r['settled'])
                break
    return {k:np.asarray(v) for k,v in a.items()}

def join(parts):
    keys=sorted(set().union(*(p.keys() for p in parts)))
    return {k:np.concatenate([a[k] for a in parts if k in a]) for k in keys}

def fit(parts,day):
    v=venue_before(parts,day)
    a=join(parts)
    valid=a['visible']<=start(day)
    exact=a['pairTime']<start(day)
    weights=[posterior(a['x'+str(i)][valid],a['y'+str(i)][valid],True).tolist() for i in range(3)]
    pair=posterior(a['xp'][exact],a['yp'][exact],True).tolist()
    return dict(schema='x20-spread-mass-v1',day=day,train=[int(valid.sum()),int(exact.sum())],
                weights=weights,venue=dict(v),pair=pair)

def canonical(data):
    return json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)
def signature(data):
    return hashlib.sha256(canonical(data).encode()).hexdigest()

def seed():
    from x20_trio_check import inputs
    from x20_pair_budget import prepare,fit as reference_fit
    rows=inputs()
    ready=prepare(rows)
    parts=[]
    for day,items in groupby(sorted(rows.values(),key=lambda r:r['day']),key=lambda r:r['day']):
        parts.append(block(parts,list(items)))
    payload=join(parts)
    out=Path('research/model_input/x20_through_20261229.npz')
    out.parent.mkdir(exist_ok=True)
    assert not out.exists()
    np.savez_compressed(out,**payload)
    with np.load(out,allow_pickle=False) as data:
        checked=dict(data)
    assert all(np.array_equal(checked[k],payload[k]) for k in payload)
    print('REP seed',canonical(dict(sha=hashlib.sha256(out.read_bytes()).hexdigest(),size=out.stat().st_size)))
    for day in ['2026-12-29','2026-12-30']:
        model=fit([checked],day)
        pair,n=reference_fit(ready,rows,day,ready[0]['X'].shape)
        assert model['train'][1]==n and np.allclose(pair,model['pair'],rtol=0,atol=1e-12)
        if day=='2026-12-29':assert model['train']==[4370,2659]
        print('REP weights_'+day,canonical(model))
    print('REP complete true')

if __name__=='__main__':seed()
