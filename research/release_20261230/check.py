"""In-memory reproduction only. Never writes or changes a prediction ledger."""
import json,gzip,sys,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import x20_live_rules as app

def digest(items):
    return hashlib.sha256(json.dumps(items,separators=(',',':'),sort_keys=True).encode()).hexdigest()
source=json.loads(Path('research/results/x20_stability_20261230.json').read_bytes())
d='2026-12-29'
pin=source['dailyPins'][d]
buf=Path('forward-cache',d+'-'+pin['live']+'-'+pin['ind']+'.gz').read_bytes()
assert hashlib.sha256(buf).hexdigest()==pin['sha']
records=sorted(json.loads(gzip.decompress(buf)),key=lambda r:r['cut'])
model=json.loads(Path('research/release_20261230/weights29.json').read_bytes())
assert model['day']==d
log=defaultdict(list);mix=[];pairs=[];graded=defaultdict(list)
for r in records:
    v=r['v']
    seen=set()
    for m in (8,5):
        o=r['windows'][str(m)]
        assert o['decision']==r['cut']-m*60
        prev=[h for at,h in log[v,m] if at<=o['decision']]
        counts={i:(sum(i in h for h in prev),sum(h.get(i,0) for h in prev)) for i in 'FET'}
        new=app.forecast(o,r['kind'],v,counts,model,set(app.RULES)-seen)
        for k,z in new.items():
            if k==app.MIX:
                mix.append([r['k'],m,z['mode']=='alert',[z['p'],z['u'],z['e']]])
            else:
                prob=app.distribution(app.design(o)[0],np.asarray(model['pair']))
                ten=sorted(app.S,key=lambda t:(-prob[t],t))[:10]
                pairs.append([[d,r['k']],m,dict(mass80=z['p'],fit10=ten)])
            z['live']=True
            app.grade(r,k,z)
            graded[k].append(z)
            seen.add(k)
        h={};w=r['w']
        if o['ax']:
            a,b=o['ax']
            h.update(F=all(i in w for i in a),E=all(i not in w for i in b))
        if o['t']:h['T']=w[2] in o['t']
        if r.get('settled'):log[v,m].append((r['settled'],h))
actual=dict(mixed=digest(sorted(mix)),pair=digest(sorted(pairs)))
print('REP hash',json.dumps(actual))
for k in app.RULES:
    print('REP '+k,json.dumps(app.metrics(graded[k])))
assert actual['mixed']==source['daily'][d]['hash']['spread']
assert actual['pair']==source['validation']['hash']
for k,name in [(app.MIX,'joint'),(app.PAIR,'mass80')]:
    s=app.metrics(graded[k]);expected=source['daily'][d][name]
    assert [s[i] for i in ('graded','hits','hitPct','stake','paid','net','roi','refund')]==expected[:7]+[expected[9]]
print('REP complete true')
