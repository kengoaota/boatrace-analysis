import csv,gzip,hashlib,json,io
from pathlib import Path
from collections import Counter,defaultdict
root=Path('annual-tail/2026-12-13')
skip=root/'skip-v1'
b=(root/'all.csv.gz').read_bytes()
assert hashlib.sha256(b).hexdigest()==json.loads((root/'manifest.json').read_text())['files']['all.csv.gz']
def key(r):return r.get('date',r.get('day')),int(r['venue']),int(r['race'])
outcomes={key(r):(r['trifecta'],int(r['yen'])) for r in csv.DictReader(io.StringIO(gzip.decompress(b).decode('utf-8-sig')))}
groups=defaultdict(Counter);seen=set();hits=[]
for path in ('walkforward.json.gz','audit.json.gz'):
    for r in json.loads(gzip.decompress((skip/path).read_bytes())):
        k=key(r)
        assert k not in seen
        seen.add(k)
        t,y=outcomes[k]
        if 'original' in r:
            assert r['old']==(y if t in r['original'] else 0)
        assert r['old'] in (0,y)
        keep=r['keep']['agreement']
        if r['old']>=10000:hits.append([*k,t,y,keep])
        for period in ('all',k[0][:7],r.get('fold','Q4')):
            for group in ('before','kept' if keep else 'skipped'):
                groups[period+'/'+group].update(n=1,high=int(y>=10000),hit=int(r['old']>=10000),paid_high=r['old'] if y>=10000 else 0)
assert len(seen)==4378 and len(hits)==20 and groups['all/kept']['n']==3774
(skip/'high_counts.json').write_text(json.dumps(dict(groups=groups,hits=hits),sort_keys=True,indent=2)+'\n')
