import gzip,json,hashlib
from pathlib import Path
from collections import defaultdict
s=Path('annual-tail/2026-12-13/skip-v1')
raw=(s/'swap-v1.json.gz').read_bytes()
stats=defaultdict(list)
seen=set()
for d,v,r,a,b,c,g,t,y in sorted(json.loads(gzip.decompress(raw))):
    assert (d,v,r) not in seen and len({a,b,c})==3
    seen.add((d,v,r))
    for k,add in dict(base=False,always=True,positive=g>0,clear=g>=1).items():
        for period in ['all',d[:7],'Q'+str((int(d[5:7])-1)//3+1)]:
            stats[k+'/'+period].append((y if t in (a,b) else 0,100*add,y if add and t==c else 0))
def summary(stake,w):
    w=sorted(filter(bool,w),reverse=True)
    return dict(stake=stake,hits=len(w),high=sum(x>=10000 for x in w),paid=sum(w),net=sum(w)-stake,roi=[round(sum(w[i:])*100/stake,2) if stake else None for i in (0,1,3)])
def report(rows):
    a,b,c=zip(*rows)
    return dict(extra=summary(sum(b),c),total=summary(sum(b)+200*len(rows),[x+y for x,y in zip(a,c)]))
results={k:report(z) for k,z in stats.items()}
assert len(seen)==814 and results['base/all']['total']['net']==94220 and results['always/all']['total']['hits']==36
(s/'extra-v1.json').write_text(json.dumps(dict(source=hashlib.sha256(raw).hexdigest(),retrospective=True,production_eligible=False,roi='all, omit top 1, omit top 3 keeping costs',results=results),indent=2))
