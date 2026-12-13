import json,gzip,hashlib,itertools
from pathlib import Path
from collections import defaultdict
s=Path('annual-tail/2026-12-13/skip-v1')
raw=(s/'miss-v1.json.gz').read_bytes()
assert hashlib.sha256(raw).hexdigest()==json.loads((s/'miss-v1.json').read_text())['audit_sha']
stats=defaultdict(list)
def variants(u,i):
    return [u[:i]+z+u[i+1:] for z in '123456' if z not in u]
for d,v,r,t,y,rank,common,a,b in json.loads(gzip.decompress(raw)):
    if set(a)!=set(b) or a[0][0]==a[1][0]:continue
    cases={'base':[a]}
    for pos in [[0],[1],[2],range(3)]:
        tag=str(pos[0]+1) if len(pos)==1 else 'any'
        x,z=([w for i in pos for w in variants(u,i)] for u in a)
        cases['one'+tag]=[(w,a[1]) for w in x]+[(a[0],w) for w in z]
        cases['both'+tag]=[(w,h) for w,h in itertools.product(x,z) if w!=h]
        cases['change_top'+tag]=[(w,a[1]) for w in x]
        cases['change_second'+tag]=[(a[0],w) for w in z]
    for k,pairs in cases.items():
        pairs=[(i,j) for i,j in pairs if i!=j]
        assert pairs
        prob=sum(t in pair for pair in pairs)/len(pairs)
        stats[k].append((prob,prob*(y>=10000),prob*y))
out={}
for k,rows in stats.items():
    assert len(rows)==814
    hits,high,paid=map(sum,zip(*rows))
    out[k]=[round(z,3) for z in (hits,high,paid,paid-162800,paid/1628)]
assert out['base'][2]==257020
(s/'random-v1.json').write_text(json.dumps(dict(retrospective=True,columns='mean hits, high hits, payout, profit, roi percent',results=out),indent=2))
